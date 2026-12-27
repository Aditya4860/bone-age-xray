import subprocess
import sys
from pathlib import Path

import cv2
import pandas as pd
import pytest
from conftest import Workspace

from boneage.report import check_consistency, describe_comparison, plot_learning_curve

REPO = Path(__file__).parents[1]
HISTORY = pd.DataFrame({"epoch": [1, 2, 3], "train_mae": [30.0, 20.0, 10.0], "val_mae": [25.0, 12.0, 14.0]})


def write_run(workspace: Workspace, name: str, error: float) -> None:
    run_dir = workspace.root / "outputs" / name
    run_dir.mkdir(parents=True)
    predictions = pd.read_csv(workspace.root / "labels.csv").head(20).assign(predicted=lambda table: table["boneage"])
    predictions["predicted"] += [error, -error] * 10
    predictions.to_csv(run_dir / "val_predictions.csv", index=False)
    HISTORY.assign(val_mae=[error + 5, error, error + 1]).to_csv(run_dir / "history.csv", index=False)


def test_the_curve_names_the_best_epoch() -> None:
    axis = plot_learning_curve(HISTORY, "run9").axes[0]
    assert axis.get_title(loc="left") == "run9: best validation error 12.00 months, at epoch 2"
    assert [text.get_text() for text in axis.get_legend().get_texts()] == [
        "Training images (augmented)",
        "Validation images",
    ]


def test_a_history_that_disagrees_with_the_predictions_is_refused() -> None:
    predictions = pd.DataFrame({"male": [True, False], "boneage": [100.0, 100.0], "predicted": [112.0, 88.0]})
    check_consistency(HISTORY, predictions)
    with pytest.raises(ValueError, match="12.000"):
        check_consistency(HISTORY, predictions.assign(predicted=[101.0, 99.0]))


def test_the_better_run_is_named() -> None:
    truth = pd.DataFrame({"id": range(40), "boneage": [100.0] * 40})
    close = truth.assign(predicted=[101.0, 98.0] * 20)
    far = truth.assign(predicted=[106.0, 93.0] * 20)
    assert describe_comparison("a", "b", close, far).endswith("a is better")
    assert describe_comparison("a", "b", far, close).endswith("a is worse")
    assert describe_comparison("a", "a", far, far).endswith("a tie")


def test_the_command_writes_the_curve_and_the_worst_cases(workspace: Workspace) -> None:
    write_run(workspace, "first", 9.0)
    write_run(workspace, "second", 4.0)
    (workspace.root / "cache" / "64").rename(workspace.root / "cache" / "384")
    figures = workspace.root / "figures"
    command = [sys.executable, "-m", "boneage.report", "second", "--against", "first"]
    command += ["--machine", str(workspace.machine_yaml), "--figure-dir", str(figures)]
    output = subprocess.run(command, cwd=REPO, check=True, capture_output=True, text=True).stdout
    assert "second minus first: -5.00 months" in output
    assert "second is better" in output
    assert (figures / "second_learning_curve.png").stat().st_size > 0
    assert cv2.imread(str(workspace.root / "outputs" / "second" / "worst_cases.png")).shape == (1064, 1064, 3)
