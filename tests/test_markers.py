import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from conftest import Workspace, write_yaml
from torch.utils.data import DataLoader

from boneage import markers
from boneage.data import TargetStats
from boneage.markers import covered, erase, study, summarise_versions
from boneage.train import Session, build_session, save_best

SIZE = 512
LETTERS = (slice(350, 440), slice(20, 125))


def draw_film(letters: str = "L", background: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Draw a hand-shaped blob on a grey film, with optional letters. Returns the image and the true hand mask."""
    image, hand = np.full((SIZE, SIZE), background, np.uint8), np.zeros((SIZE, SIZE), np.uint8)
    for canvas, value in ((image, 150), (hand, 1)):
        for x in (190, 236, 282, 328):
            cv2.line(canvas, (x, 300), (x, 120), value, 24)
        cv2.ellipse(canvas, (260, 320), (92, 72), 0, 0, 360, value, -1)
        cv2.rectangle(canvas, (216, 340), (304, 480), value, -1)
    cv2.putText(image, letters, (35, 420), cv2.FONT_HERSHEY_SIMPLEX, 2, 250, 7)
    noise = np.random.default_rng(0).normal(0, 2, image.shape)
    return np.clip(image + noise, 1, 255).astype(np.uint8), hand > 0


def total_brightness(_: Session, loader: DataLoader, __: TargetStats) -> np.ndarray:
    """Stands in for the network: the brighter an image, the higher its prediction."""
    return np.concatenate([image.sum(dim=(1, 2, 3)).numpy() for image, _, _ in loader])


def test_letters_are_erased_and_nothing_else_changes() -> None:
    image, hand = draw_film("LR")
    found = study(image)
    assert found is not None
    after = erase(image, found.markers, found)
    assert image[LETTERS].max() > 200
    assert after[LETTERS].max() < 45
    assert np.array_equal(after[hand], image[hand])
    beyond = ~covered([LETTERS], image.shape)
    assert np.array_equal(after[beyond], image[beyond])


def test_empty_boxes_match_the_markers_and_avoid_them_and_the_hand() -> None:
    image, hand = draw_film("L")
    found = study(image)
    assert found is not None
    assert len(found.empty) == len(found.markers) == 1
    (rows, columns), (empty_rows, empty_columns) = found.markers[0], found.empty[0]
    assert empty_rows.stop - empty_rows.start == rows.stop - rows.start
    assert empty_columns.stop - empty_columns.start == columns.stop - columns.start
    empty = covered(found.empty, image.shape)
    assert not (empty & hand).any()
    assert (empty & covered(found.markers, image.shape)).mean() < 0.001
    after = erase(image, found.empty, found)
    assert after[LETTERS].max() == image[LETTERS].max()
    assert np.abs(after.astype(int) - image).max() < 15


def test_images_without_letters_or_a_hand_are_left_out() -> None:
    assert study(draw_film("")[0]) is None
    assert study(np.full((SIZE, SIZE), 30, np.uint8)) is None


def test_the_summary_measures_shifts_and_the_change_in_error() -> None:
    truth = np.linspace(50, 150, 100)
    table = pd.DataFrame({"id": range(100), "boneage": truth, "original": truth + 4})
    table = table.assign(without_markers=truth + 6, without_empty_film=truth + 4)
    summary = summarise_versions(table, 7)
    assert (summary["images"], summary["left_out"]) == (100, 7)
    assert summary["prediction_moves_without_markers"] == {"mean": 2.0, "95_percent_below": 2.0, "largest": 2.0}
    assert summary["prediction_moves_without_empty_film"]["largest"] == 0
    assert summary["mae"] == {"original": 4.0, "without_markers": 6.0}
    assert summary["mae_change"] == {"difference": 2.0, "low": 2.0, "high": 2.0}


def test_the_command_compares_only_usable_images(
    workspace: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = replace(workspace.run, cache_size=SIZE)
    folder = tmp_path / "large" / str(SIZE) / "rsna_train"
    folder.mkdir(parents=True)
    split = pd.read_csv(workspace.root / "split.csv")
    ids = split.loc[split["fold"] == "val", "id"].tolist()
    for number, image_id in enumerate(ids):
        cv2.imwrite(str(folder / f"{image_id}.png"), draw_film("L" if number < 10 else "")[0])
    session = build_session(run, torch.device("cpu"), pretrained=False)
    checkpoint = tmp_path / "smoke" / "best.pt"
    checkpoint.parent.mkdir()
    stats = TargetStats.load(workspace.machine.target_stats_json)
    save_best(session, run, stats, {"epoch": 1, "val_mae": 1.0}, checkpoint)
    values = asdict(replace(workspace.machine, cache_dir=tmp_path / "large"))
    values = {name: str(value) if isinstance(value, Path) else value for name, value in values.items()}
    machine = write_yaml(tmp_path / "large.yaml", values | {"train_csv": [str(workspace.root / "labels.csv")]})

    summary = tmp_path / "results" / "markers.json"
    command = ["markers", "--checkpoint", str(checkpoint), "--machine", str(machine), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", [*command, "--summary", str(summary)])
    monkeypatch.setattr(markers, "predict_months", total_brightness)
    markers.main()
    found = json.loads(summary.read_text(encoding="utf-8"))
    assert (found["run"], found["images"], found["left_out"]) == ("smoke", 10, len(ids) - 10)
    without_markers, without_film = (found[f"prediction_moves_without_{part}"] for part in ("markers", "empty_film"))
    assert without_markers["mean"] > 5 * without_film["mean"]
