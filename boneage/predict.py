from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch

from boneage.config import FinalConfig, MachineConfig
from boneage.data import TargetStats, read_grayscale, read_image, to_tensor
from boneage.ensemble import member_checkpoint
from boneage.gradcam import find_hand, heatmap, overlay_heat, to_colour
from boneage.preprocess import pad_to_square, resize_square
from boneage.train import Session, load_checkpoint
from boneage.transforms import view_transform

COLOUR_LIMIT = 8.0


@dataclass(frozen=True)
class Estimate:
    """The answer for one X-ray. `picture` is the X-ray in RGB with the heatmap of the original view laid over it.

    `plausible` is false when the file is a colour picture or shows no clear hand. It is a hint, not a guarantee.
    """

    months: float
    picture: np.ndarray
    plausible: bool


def is_colourful(path: Path) -> bool:
    """Tell colour pictures from X-rays by the average gap between the strongest and weakest colour of each pixel."""
    return float(np.ptp(read_image(path, cv2.IMREAD_COLOR), axis=2).mean()) > COLOUR_LIMIT


@dataclass(frozen=True)
class Member:
    """One trained run of the final model, with the pipeline of each view it predicts."""

    session: Session
    stats: TargetStats
    cache_size: int
    pipelines: tuple[A.Compose, ...]

    def prepare(self, square: np.ndarray) -> torch.Tensor:
        """Return one 1xHxW image per view, stacked."""
        pixels = resize_square(square, self.cache_size)[..., np.newaxis]
        images = [to_tensor(pipeline(image=pixels)["image"]) for pipeline in self.pipelines]
        return torch.stack(images).to(self.session.device)

    @torch.inference_mode()
    def predict(self, images: torch.Tensor, male: torch.Tensor) -> np.ndarray:
        with torch.autocast(self.session.device.type, enabled=self.session.amp):
            outputs = self.session.model(images, male.expand(len(images), 1))
        return self.stats.to_months(outputs.float().cpu().numpy().astype(np.float64))


class BoneAgePredictor:
    """Applies the final model to single X-ray files, prepared exactly as the training images were."""

    def __init__(self, config: FinalConfig, machine: MachineConfig, device: torch.device) -> None:
        self.device = device
        self.members = [self._load(member_checkpoint(name, machine), config) for name in config.members]

    def _load(self, checkpoint: Path, config: FinalConfig) -> Member:
        session, run, stats = load_checkpoint(checkpoint, self.device)
        session.model.eval()
        return Member(session, stats, run.cache_size, tuple(view_transform(run, view) for view in config.views))

    def estimate(self, path: Path, male: bool) -> Estimate:
        square = pad_to_square(read_grayscale(path))
        sex = torch.tensor([[float(male)]], device=self.device)
        prepared = [member.prepare(square) for member in self.members]
        months = [member.predict(images, sex) for member, images in zip(self.members, prepared, strict=True)]
        heat = heatmap(self.members[0].session.model, prepared[0][0], sex)
        shown = resize_square(square, len(heat))
        picture = cv2.cvtColor(overlay_heat(to_colour(shown), heat), cv2.COLOR_BGR2RGB)
        plausible = find_hand(shown) is not None and not is_colourful(path)
        return Estimate(float(np.concatenate(months).mean()), picture, plausible)
