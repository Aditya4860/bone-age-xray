import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from conftest import Workspace
from torch import nn

from boneage.gradcam import (
    AREA_LIMITS,
    choose_good_cases,
    find_hand,
    heatmap,
    looks_like_a_hand,
    outside_shares,
    summarise_shares,
)
from boneage.train import train

REPO = Path(__file__).parents[1]
SIZE = 256


class SplitBrightness(nn.Module):
    """Two feature maps: one lights up at bright spots, the other at dark spots."""

    feature_info = [{"module": "last", "reduction": 1}]

    def __init__(self) -> None:
        super().__init__()
        self.last = nn.Sequential(nn.Conv2d(1, 2, kernel_size=1, bias=False), nn.ReLU())
        self.last[0].weight = nn.Parameter(torch.tensor([1.0, -1.0]).view(2, 1, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.last(image)


class SpotNetwork(nn.Module):
    def __init__(self, bright_weight: float, dark_weight: float) -> None:
        super().__init__()
        self.backbone = SplitBrightness()
        self.weights = nn.Parameter(torch.tensor([bright_weight, dark_weight]))

    def forward(self, image: torch.Tensor, male: torch.Tensor) -> torch.Tensor:
        return (self.backbone(image).mean(dim=(2, 3)) * self.weights).sum(dim=1) + male.squeeze(1)


def draw_xray(background: int = 20, brightness: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Draw a hand-shaped blob with darker fingers and a bright marker. Returns the X-ray and the true hand mask."""
    image = np.full((SIZE, SIZE), background, np.uint8)
    hand = np.zeros((SIZE, SIZE), np.uint8)
    for x in (95, 118, 141, 164):
        cv2.line(image, (x, 150), (x, 60), int(background + 0.7 * (brightness - background)), 12)
        cv2.line(hand, (x, 150), (x, 60), 1, 12)
    cv2.ellipse(image, (130, 160), (46, 36), 0, 0, 360, brightness, -1)
    cv2.ellipse(hand, (130, 160), (46, 36), 0, 0, 360, 1, -1)
    cv2.rectangle(image, (108, 170), (152, 240), brightness, -1)
    cv2.rectangle(hand, (108, 170), (152, 240), 1, -1)
    cv2.putText(image, "L", (25, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 4)
    noise = np.random.default_rng(0).normal(0, 2, image.shape)
    return np.clip(image + noise, 1, 255).astype(np.uint8), hand > 0


@pytest.mark.parametrize(("weights", "expected"), [((1.0, 0.0), (10, 12)), ((0.0, -1.0), (40, 50))])
def test_the_heat_is_where_the_answer_comes_from(weights: tuple[float, float], expected: tuple[int, int]) -> None:
    image = torch.zeros(1, 64, 64)
    image[0, 10, 12], image[0, 40, 50] = 1.0, -1.0
    heat = heatmap(SpotNetwork(*weights), image, torch.ones(1))
    assert np.unravel_index(heat.argmax(), heat.shape) == expected
    assert heat.max() == pytest.approx(1.0, abs=1e-3)
    assert np.count_nonzero(heat > 0.5) == 1


@pytest.mark.parametrize(("background", "brightness"), [(20, 120), (8, 14), (90, 170)])
def test_the_hand_is_outlined_without_its_marker(background: int, brightness: int) -> None:
    image, truth = draw_xray(background, brightness)
    if brightness < 20:
        image = np.where(truth, brightness, background).astype(np.uint8)
    hand = find_hand(image)
    assert (hand & truth).sum() / (hand | truth).sum() > 0.85
    assert not hand[170:205, 20:50].any()


def test_an_unclear_outline_is_rejected() -> None:
    framed, _ = draw_xray()
    framed[:30], framed[-30:], framed[:, :30], framed[:, -30:] = 200, 200, 200, 200
    cv2.rectangle(framed, (108, 170), (152, SIZE), 200, -1)
    assert find_hand(framed) is None
    assert find_hand(np.zeros((SIZE, SIZE), np.uint8)) is None


def test_an_outline_along_the_film_edge_is_not_a_hand() -> None:
    film = np.ones((100, 100), dtype=bool)
    palm = np.zeros_like(film)
    palm[30:100, 35:65] = True
    frame = film.copy()
    frame[8:92, 8:92] = False
    assert looks_like_a_hand(palm, film)
    assert AREA_LIMITS[0] < frame.mean() < AREA_LIMITS[1]
    assert not looks_like_a_hand(frame, film)
    assert not looks_like_a_hand(palm & (np.arange(100) > 60), film)


def test_only_heat_beyond_the_reach_counts_as_outside() -> None:
    hand = np.zeros((40, 40), dtype=bool)
    hand[10:20, 10:20] = True
    heat = np.zeros((40, 40), np.float32)
    heat[15, 15], heat[15, 22], heat[35, 35], heat[36, 36] = 1.0, 0.6, 0.6, 0.2
    shares = outside_shares(heat, hand, reach=3)
    assert shares["heat_outside"] == pytest.approx(0.8 / 2.4)
    assert shares["strong_heat_outside"] == pytest.approx(1 / 3)
    assert outside_shares(heat, hand, reach=0)["strong_heat_outside"] == pytest.approx(2 / 3)
    assert 0.7 < shares["area_outside"] < 0.95


def test_a_summary_without_any_outline_has_no_averages() -> None:
    empty = pd.DataFrame(columns=["id", "heat_outside", "strong_heat_outside", "area_outside"])
    assert summarise_shares(empty, 5) == {
        "images": 0,
        "without_clear_outline": 5,
        "heat_outside": None,
        "strong_heat_outside": None,
        "area_outside": None,
    }


def test_good_cases_are_accurate_and_cover_all_ages() -> None:
    ages = np.arange(1.0, 121.0)
    errors = np.where(np.arange(120) % 10 == 4, 0.0, 9.0)
    predictions = pd.DataFrame({"id": range(120), "male": True, "boneage": ages, "predicted": ages + errors})
    chosen = choose_good_cases(predictions.sample(frac=1, random_state=0), 12)
    assert chosen["boneage"].tolist() == [5.0 + 10 * group for group in range(12)]
    assert chosen.dtypes.to_dict() == predictions.dtypes.to_dict()


def test_the_command_writes_both_galleries_and_only_numbers_to_the_results(
    make_workspace: Callable[[str], Workspace],
) -> None:
    workspace = make_workspace("gradcam")
    train(workspace.run, workspace.machine, torch.device("cpu"))
    summary = workspace.root / "results" / "summary.json"
    command = [
        sys.executable,
        "-m",
        "boneage.gradcam",
        "--checkpoint",
        str(workspace.root / "checkpoints/smoke/best.pt"),
    ]
    command += ["--machine", str(workspace.machine_yaml), "--device", "cpu", "--sample", "4", "--summary", str(summary)]
    subprocess.run(command, cwd=REPO, check=True, capture_output=True, text=True)
    values = json.loads(summary.read_text(encoding="utf-8"))
    assert values["run"] == "smoke"
    for name, count in {"good": 12, "worst": 12, "random": 4}.items():
        assert values[name]["images"] + values[name]["without_clear_outline"] == count
    for name in ("good", "worst"):
        gallery = cv2.imread(str(workspace.root / "outputs" / "smoke" / "gradcam" / f"{name}.png"))
        assert gallery.shape == (4 * (256 + 22), 3 * 512, 3)
    assert [path.name for path in summary.parent.iterdir()] == ["summary.json"]
