import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import Workspace

from boneage.data import TargetStats
from boneage.evaluate import compare_runs, error_table, load_checkpoint, predict_internal_fold, worst_cases
from boneage.train import build_session, save_best, train

REPO = Path(__file__).parents[1]
CPU = torch.device("cpu")


@pytest.fixture
def predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "male": [True, False, True, False, True, False],
            "boneage": [30.0, 59.0, 60.0, 130.0, 179.0, 180.0],
            "predicted": [40.0, 55.0, 62.0, 130.0, 173.0, 192.0],
        }
    )


def noisy_run(error: float, seed: int, count: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = np.random.default_rng(0).uniform(12, 220, count)
    return pd.DataFrame({"id": np.arange(count), "boneage": months, "predicted": months + rng.normal(0, error, count)})


def test_errors_are_split_by_sex_and_age_band(predictions: pd.DataFrame) -> None:
    table = error_table(predictions)
    assert table["images"].to_dict() == {
        "all": 6,
        "girls": 3,
        "boys": 3,
        "0-5 years": 2,
        "5-10 years": 1,
        "10-15 years": 2,
        "15+ years": 1,
    }
    assert table.loc["all", "mae"] == pytest.approx(34 / 6)
    assert table.loc["all", "bias"] == pytest.approx(14 / 6)
    assert table.loc["boys", "mae"] == pytest.approx(6.0)
    assert table.loc["0-5 years", "bias"] == pytest.approx(3.0)
    assert table.loc["10-15 years", "bias"] == pytest.approx(-3.0)


def test_worst_cases_come_first_whatever_their_direction(predictions: pd.DataFrame) -> None:
    assert worst_cases(predictions, 3)["id"].tolist() == [6, 1, 5]


def test_a_real_difference_is_found_and_identical_runs_tie() -> None:
    good, bad = noisy_run(5, seed=1), noisy_run(8, seed=2)
    result = compare_runs(bad, good.sample(frac=1, random_state=3))
    expected = (bad["predicted"] - bad["boneage"]).abs().mean() - (good["predicted"] - good["boneage"]).abs().mean()
    assert result.difference == pytest.approx(expected)
    assert result.low > 0
    assert not result.is_tie
    assert compare_runs(good, bad).high < 0
    assert compare_runs(good, good).is_tie


def test_the_range_is_right_about_95_percent_of_the_time() -> None:
    ties = [compare_runs(noisy_run(6, 10 + 2 * trial), noisy_run(6, 11 + 2 * trial)).is_tie for trial in range(400)]
    assert 0.92 <= np.mean(ties) <= 0.98


def test_runs_on_different_images_are_not_compared(predictions: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="same images"):
        compare_runs(predictions, predictions.iloc[:-1])


def test_weights_saved_before_chunk_size_existed_still_load(workspace: Workspace, tmp_path: Path) -> None:
    session = build_session(workspace.run, CPU, pretrained=False)
    path = tmp_path / "best.pt"
    save_best(session, workspace.run, TargetStats(mean=127.0, std=41.0), {"epoch": 1, "val_mae": 11.0}, path)
    state = torch.load(path, weights_only=True)
    del state["run"]["chunk_size"]
    torch.save(state, path)
    _, run, _ = load_checkpoint(path, CPU)
    assert run == replace(workspace.run, chunk_size=None)


def test_a_saved_checkpoint_gives_the_predictions_it_was_saved_with(
    make_workspace: Callable[[str], Workspace],
) -> None:
    workspace = make_workspace("trained")
    record = train(workspace.run, workspace.machine, CPU)
    checkpoint = workspace.root / "checkpoints" / "smoke" / "best.pt"
    _, run, _ = load_checkpoint(checkpoint, CPU)
    assert run == workspace.run
    saved = pd.read_csv(workspace.root / "outputs" / "smoke" / "val_predictions.csv")
    again = predict_internal_fold(checkpoint, workspace.machine, CPU)
    pd.testing.assert_frame_equal(again, saved, atol=2e-3)
    command = [sys.executable, "-m", "boneage.evaluate", "--checkpoint", str(checkpoint)]
    command += ["--machine", str(workspace.machine_yaml), "--device", "cpu"]
    output = subprocess.run(command, cwd=REPO, check=True, capture_output=True, text=True).stdout
    assert f"{record.best_mae:.2f}" in output
