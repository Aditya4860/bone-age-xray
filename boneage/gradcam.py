import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import RawScoresOutputTarget
from torch import nn

from boneage.config import MachineConfig, load_machine_config
from boneage.data import BoneAgeDataset, read_grayscale
from boneage.evaluate import signed_errors, worst_cases
from boneage.model import BoneAgeNet
from boneage.preprocess import cached_folder
from boneage.train import DEFAULT_MACHINE, IMAGE_SOURCE, PREDICTIONS_NAME, load_checkpoint
from boneage.transforms import eval_transform

GALLERY_IMAGES = 12
GALLERY_COLUMNS = 6
SAMPLE_IMAGES = 200
SAMPLE_SEED = 42
SUMMARY_PATH = Path("results/gradcam_summary.json")
OUTPUT_NAME = "gradcam"
DECIMALS = 3
STRONG_HEAT = 0.5

MASK_SIZE = 256
MASK_SMOOTHING = 1.5
MASK_MARGIN = 7
MASK_KERNEL = 5
MASK_ROUNDS = 3
MASK_LEVEL = 0.3
BACKGROUND_GAP = 6
BACKGROUND_BLUR = 21
BRIGHT_PERCENTILE = 98
BORDER_SHARE = 0.08
MAX_BORDER_COVER = 0.4
AREA_LIMITS = (0.04, 0.45)
SHARES = ("heat_outside", "strong_heat_outside", "area_outside")

TILE = 256
CAPTION_HEIGHT = 22
HEAT_OPACITY = 0.4
OUTLINE_COLOUR = (255, 255, 255)


class FixedSex(nn.Module):
    """Wraps the network with one child's sex, because Grad-CAM passes only the image."""

    def __init__(self, network: BoneAgeNet, male: torch.Tensor) -> None:
        super().__init__()
        self.network = network
        self.male = male

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.network(image, self.male.expand(len(image), 1)).unsqueeze(1)


class TwoWayGradCAM(GradCAM):
    """Grad-CAM for a predicted number: areas that lower the age count as much as areas that raise it."""

    def get_cam_image(self, *arguments: object, **options: object) -> np.ndarray:
        return np.abs(super().get_cam_image(*arguments, **options))


def last_feature_layer(network: BoneAgeNet) -> nn.Module:
    return network.backbone.get_submodule(network.backbone.feature_info[-1]["module"])


def heatmap(network: BoneAgeNet, image: torch.Tensor, male: torch.Tensor) -> np.ndarray:
    """Return an HxW map from 0 to 1 of how much each area moves the predicted age of one 1xHxW image."""
    with TwoWayGradCAM(model=FixedSex(network, male.view(1, 1)), target_layers=[last_feature_layer(network)]) as cam:
        return cam(input_tensor=image.unsqueeze(0), targets=[RawScoresOutputTarget()])[0]


def blur_within(values: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Smooth the values using only the pixels inside `area`, which also fills in the rest."""
    weights = cv2.GaussianBlur(area.astype(np.float32), (0, 0), BACKGROUND_BLUR)
    total = cv2.GaussianBlur(np.where(area, values, 0).astype(np.float32), (0, 0), BACKGROUND_BLUR)
    return total / np.maximum(weights, np.finfo(np.float32).eps)


def centre_mask(size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    mask[size // 4 : -(size // 4), size // 4 : -(size // 4)] = True
    return mask


def central_part(area: np.ndarray) -> np.ndarray:
    """Keep the connected part that covers most of the centre of the image."""
    count, parts = cv2.connectedComponents(area.astype(np.uint8))
    overlap = np.bincount(parts[centre_mask(len(area))], minlength=count)
    overlap[0] = 0
    return parts == overlap.argmax() if overlap.any() else np.zeros_like(area)


def looks_like_a_hand(hand: np.ndarray, film: np.ndarray) -> bool:
    """Reject outlines that are too small or large, or that follow the edge of the film, as bright frames do."""
    side = int(2 * BORDER_SHARE * len(film)) + 1
    border = film & (cv2.erode(film.astype(np.uint8), np.ones((side, side)), borderValue=0) == 0)
    low, high = AREA_LIMITS
    return low <= hand.mean() <= high and hand[border].mean() <= MAX_BORDER_COVER


def find_hand(image: np.ndarray) -> np.ndarray | None:
    """Outline the hand in a square X-ray by brightness. Returns a mask, or None when no believable outline is found."""
    small = cv2.resize(image, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA)
    film = cv2.erode((small > 0).astype(np.uint8), np.ones((MASK_MARGIN, MASK_MARGIN))) > 0
    middle = film & centre_mask(MASK_SIZE)
    if not middle.any():
        return None
    smooth = cv2.GaussianBlur(small, (0, 0), MASK_SMOOTHING).astype(np.float32)
    values = np.minimum(smooth, max(np.percentile(smooth[middle], BRIGHT_PERCENTILE), 1))
    scaled = (255 * values / values.max()).astype(np.uint8)
    level, _ = cv2.threshold(scaled[middle].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hand = central_part(film & (scaled > level))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MASK_KERNEL, MASK_KERNEL))
    for _ in range(MASK_ROUNDS):
        away = film & (cv2.dilate(hand.astype(np.uint8), kernel, iterations=BACKGROUND_GAP) == 0)
        if not hand.any() or not away.any():
            return None
        background = blur_within(values, away)
        contrast = np.maximum(blur_within(values, hand) - background, 0)
        bright = film & (values > background + MASK_LEVEL * contrast)
        hand = central_part(cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0)
    outline, _ = cv2.findContours(hand.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = cv2.drawContours(np.zeros((MASK_SIZE, MASK_SIZE), np.uint8), outline, -1, 1, cv2.FILLED)
    if not looks_like_a_hand(filled > 0, film):
        return None
    return cv2.resize(filled, image.shape, interpolation=cv2.INTER_NEAREST) > 0


def outside_shares(heat: np.ndarray, hand: np.ndarray, reach: int) -> dict[str, float]:
    """Return the shares of all heat, of strongly heated area and of image area that lie outside the hand.

    A heatmap is coarse, so anything within `reach` pixels of the hand still counts as the hand.
    """
    size = 2 * reach + 1
    near = cv2.dilate(hand.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
    strong = heat >= STRONG_HEAT
    return {
        "heat_outside": float(heat[~near].sum() / max(heat.sum(), np.finfo(np.float32).eps)),
        "strong_heat_outside": float((strong & ~near).sum() / max(strong.sum(), 1)),
        "area_outside": float((~near).mean()),
    }


def choose_good_cases(predictions: pd.DataFrame, count: int) -> pd.DataFrame:
    """Take the most accurate prediction from each of `count` equal groups of increasing true age."""
    ordered = predictions.assign(error=signed_errors(predictions).abs()).sort_values(["boneage", "id"])
    groups = np.array_split(np.arange(len(ordered)), count)
    best = [ordered.iloc[group].sort_values("error", kind="stable").iloc[0] for group in groups]
    return pd.DataFrame(best).drop(columns="error").astype(predictions.dtypes.to_dict()).reset_index(drop=True)


def to_colour(image: np.ndarray) -> np.ndarray:
    """Stretch a grayscale X-ray over the full brightness range and return it as BGR."""
    return cv2.cvtColor(cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)


def overlay_heat(picture: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """Lay a heatmap from 0 to 1 over a BGR picture of the same size."""
    colour = cv2.applyColorMap((255 * heat).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.addWeighted(picture, 1 - HEAT_OPACITY, colour, HEAT_OPACITY, 0)


def draw_tile(image: np.ndarray, heat: np.ndarray, hand: np.ndarray | None, caption: str) -> np.ndarray:
    grey = to_colour(image)
    both = overlay_heat(grey, heat)
    if hand is not None:
        outline, _ = cv2.findContours(hand.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(both, outline, -1, OUTLINE_COLOUR, 2)
    pair = np.hstack([cv2.resize(part, (TILE, TILE), interpolation=cv2.INTER_AREA) for part in (grey, both)])
    strip = np.zeros((CAPTION_HEIGHT, pair.shape[1], 3), np.uint8)
    cv2.putText(strip, caption, (6, CAPTION_HEIGHT - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, OUTLINE_COLOUR, 1, cv2.LINE_AA)
    return np.vstack([pair, strip])


def make_gallery(tiles: list[np.ndarray]) -> np.ndarray:
    columns = GALLERY_COLUMNS // 2
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    return np.vstack([np.hstack(tiles[start : start + columns]) for start in range(0, len(tiles), columns)])


class Inspector:
    """Computes heatmaps and hand outlines for images of the internal fold."""

    def __init__(
        self, checkpoint: Path, predictions: pd.DataFrame, machine: MachineConfig, device: torch.device
    ) -> None:
        session, run, stats = load_checkpoint(checkpoint, device)
        self.network = session.model.eval()
        self.device = device
        self.folder = cached_folder(IMAGE_SOURCE, run.cache_size, machine.cache_dir, machine.archive_root)
        self.dataset = BoneAgeDataset(predictions, self.folder, stats, eval_transform(run))
        self.position = {int(image_id): index for index, image_id in enumerate(predictions["id"])}
        self.reach = self.network.backbone.feature_info[-1]["reduction"] // 2

    def inspect(self, image_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        image, male, _ = self.dataset[self.position[image_id]]
        heat = heatmap(self.network, image.to(self.device), male.to(self.device))
        shown = cv2.resize(read_grayscale(self.folder / f"{image_id}.png"), heat.shape, interpolation=cv2.INTER_AREA)
        return shown, heat, find_hand(shown)

    def measure(self, image_ids: list[int]) -> pd.DataFrame:
        """Return the outside shares of the images whose hand outline is believable."""
        rows = []
        for image_id in image_ids:
            _, heat, hand = self.inspect(image_id)
            if hand is not None:
                rows.append({"id": image_id} | outside_shares(heat, hand, self.reach))
        return pd.DataFrame(rows, columns=["id", *SHARES])

    def gallery(self, cases: pd.DataFrame) -> np.ndarray:
        tiles = []
        for row in cases.itertuples(index=False):
            sex = "boy" if row.male else "girl"
            caption = f"{row.id} {sex}: true {row.boneage:.0f}, predicted {row.predicted:.0f} months"
            tiles.append(draw_tile(*self.inspect(int(row.id)), caption))
        return make_gallery(tiles)


def summarise_shares(shares: pd.DataFrame, asked: int) -> dict[str, float | int | None]:
    """Average the shares over the images. `without_clear_outline` counts images left out of the averages."""
    averages = {name: round(float(shares[name].mean()), DECIMALS) if len(shares) else None for name in SHARES}
    return {"images": len(shares), "without_clear_outline": asked - len(shares)} | averages


def main() -> None:
    parser = argparse.ArgumentParser(description="Show where a model looks, using the internal validation fold.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--machine", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sample", type=int, default=SAMPLE_IMAGES, help="random images used for the measurements")
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    arguments = parser.parse_args()
    machine = load_machine_config(arguments.machine)
    run_dir = machine.output_dir / arguments.checkpoint.parent.name
    predictions = pd.read_csv(run_dir / PREDICTIONS_NAME)
    inspector = Inspector(arguments.checkpoint, predictions, machine, torch.device(arguments.device))

    folder = run_dir / OUTPUT_NAME
    folder.mkdir(parents=True, exist_ok=True)
    groups = {
        "good": choose_good_cases(predictions, min(GALLERY_IMAGES, len(predictions))),
        "worst": worst_cases(predictions, GALLERY_IMAGES),
    }
    summary: dict[str, object] = {"run": arguments.checkpoint.parent.name}
    for name, cases in groups.items():
        cv2.imwrite(str(folder / f"{name}.png"), inspector.gallery(cases))
        summary[name] = summarise_shares(inspector.measure(cases["id"].tolist()), len(cases))
    sample = predictions["id"].sample(min(arguments.sample, len(predictions)), random_state=SAMPLE_SEED).tolist()
    summary["random"] = summarise_shares(inspector.measure(sample), len(sample))
    arguments.summary.parent.mkdir(parents=True, exist_ok=True)
    arguments.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {arguments.summary} and the galleries in {folder}")


if __name__ == "__main__":
    main()
