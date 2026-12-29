import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from conftest import Workspace, write_yaml

from boneage import summary
from boneage.config import View
from boneage.ensemble import column_name
from boneage.summary import COMPARED_RUNS, CONTRAST_RUN, REFERENCE_RUN, faintest, summarise_spread

SIZE = 384
VIEWS = (View(), View(shift_x=0.1))


def test_the_faintest_images_have_the_lowest_contrast(tmp_path: Path) -> None:
    for image_id, step in enumerate((90, 10, 50, 30), start=1):
        image = np.full((16, 16), 100, np.uint8)
        image[8:] += step
        cv2.imwrite(str(tmp_path / f"{image_id}.png"), image)
    assert faintest(pd.Series([1, 2, 3, 4]), tmp_path, 0.5).tolist() == [2, 4]


def test_the_spread_counts_errors_in_both_directions() -> None:
    scored = pd.DataFrame({"boneage": [100, 100, 100, 100], "predicted": [88.0, 112.0, 130.0, 101.0]})
    assert summarise_spread(scored) == {
        "images": 4,
        "share_within_12_months": 0.75,
        "median_error": 12.0,
        "largest_error": 30.0,
    }


@pytest.fixture
def finished(workspace: Workspace) -> Workspace:
    """Saved predictions with known errors: run4 is 1 month better and the run without sex 2 months worse."""
    labels, split = (pd.read_csv(workspace.root / name) for name in ("labels.csv", "split.csv"))
    fold = labels.merge(split[split["fold"] == "val"], on="id").reset_index(drop=True)
    wobble = np.tile([0.0, 0.1], len(fold) // 2)
    shifts = dict.fromkeys(COMPARED_RUNS, 5.0) | {"run4": 4.0, "ablation_nosex": 7.0}
    for run, shift in ({REFERENCE_RUN: 5.0} | shifts).items():
        folder = workspace.root / "outputs" / run
        folder.mkdir(parents=True)
        extra = wobble if run != REFERENCE_RUN else 0
        saved = fold[["id", "male", "boneage"]].assign(predicted=fold["boneage"] + shift + extra)
        saved.to_csv(folder / "val_predictions.csv", index=False)
    images = workspace.root / "cache" / str(SIZE) / "rsna_train"
    images.mkdir(parents=True)
    for step, image_id in enumerate(fold["id"]):
        cv2.imwrite(str(images / f"{image_id}.png"), np.array([[0, 10 * step]], np.uint8))
    columns = {
        column_name(member, view): fold["boneage"] + shift + view * wobble
        for member, shift in (("run4", 4.0), ("other", 6.0))
        for view in range(len(VIEWS))
    }
    shuffled = fold[["id", "male"]].assign(**columns).sample(frac=1, random_state=1)
    for name in ("averages", "final"):
        (workspace.root / "outputs" / name).mkdir()
    shuffled.to_csv(workspace.root / "outputs" / "averages" / "member_predictions.csv", index=False)
    scored = pd.DataFrame({"boneage": [100, 100], "predicted": [101.0, 120.0]})
    scored.to_csv(workspace.root / "outputs" / "final" / "scored_predictions.csv", index=False)
    return workspace


def test_the_command_writes_every_comparison(finished: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    final = {
        "frozen": True,
        "members": ["run4"],
        "views": [{"shift_x": view.shift_x, "shift_y": view.shift_y, "scale": view.scale} for view in VIEWS],
        "official_csv": "not used",
        "official_images": 2,
        "output_dir": (finished.root / "outputs" / "final").as_posix(),
        "metrics_json": "not used",
    }
    config, output = write_yaml(finished.root / "final.yaml", final), finished.root / "summary.json"
    options = ["--final-config", str(config), "--machine", str(finished.machine_yaml), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", ["summary", *options])
    summary.main()
    result = json.loads(output.read_text(encoding="utf-8"))

    differences = result["runs"]["minus_reference"]
    assert set(differences) == set(COMPARED_RUNS)
    assert differences["run4"]["difference"] == pytest.approx(-0.95)
    assert differences["ablation_nosex"]["difference"] == pytest.approx(2.05)
    assert differences["run4"]["images"] == 16
    assert result["runs"][f"{CONTRAST_RUN}_on_faintest_quarter"]["images"] == 4
    assert result["averages"]["run4 alone"] == {"mae": 4.0}
    assert result["averages"]["run4 with copies"]["compared_with"] == "run4 alone"
    assert result["averages"]["all members with copies minus the final model"]["difference"] == pytest.approx(1.0)
    assert result["final_errors"]["share_within_12_months"] == 0.5
