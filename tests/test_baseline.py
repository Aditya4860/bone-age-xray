import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from boneage.baseline import absolute_errors, mean_age_by_sex, predict_mean_age
from boneage.runlog import RunRecord, record_run

REPO = Path(__file__).parents[1]


def test_each_sex_gets_its_own_mean() -> None:
    train = pd.DataFrame({"boneage": [100, 140, 60, 80, 100], "male": [True, True, False, False, False]})
    means = mean_age_by_sex(train)
    assert means == {True: 120.0, False: 80.0}
    labels = pd.DataFrame({"boneage": [130, 70], "male": [True, False]})
    predicted = predict_mean_age(labels, means)
    assert predicted.tolist() == [120.0, 80.0]
    assert np.array_equal(absolute_errors(labels, predicted), [10.0, 10.0])


def test_the_command_learns_from_train_and_scores_val(tmp_path: Path) -> None:
    labels = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "boneage": [100, 120, 50, 70, 116, 40],
            "male": [True, True, False, False, True, False],
        }
    )
    labels.to_csv(tmp_path / "labels.csv", index=False)
    pd.DataFrame({"id": labels["id"], "fold": ["train"] * 4 + ["val"] * 2}).to_csv(tmp_path / "split.csv", index=False)
    values = yaml.safe_load((REPO / "configs" / "data.yaml").read_text(encoding="utf-8"))
    values |= {"train_csv": str(tmp_path / "labels.csv"), "split_csv": str(tmp_path / "split.csv")}
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    runs_csv = tmp_path / "runs.csv"
    command = [sys.executable, "-m", "boneage.baseline", "--config", str(tmp_path / "data.yaml")]
    subprocess.run([*command, "--runs-csv", str(runs_csv)], cwd=REPO, check=True)
    row = pd.read_csv(runs_csv).iloc[0]
    assert row["run"] == "run0"
    assert row["best_mae"] == pytest.approx((6 + 20) / 2)


def test_recording_a_run_twice_replaces_its_row(tmp_path: Path) -> None:
    runs_csv = tmp_path / "results" / "runs.csv"
    record_run(RunRecord("run0", "mean age per sex", None, 0, 33.5, 0.0, "abc1234"), runs_csv)
    record_run(RunRecord("run1", "resnet50", 256, 5, 20.0, 9.0, "abc1234"), runs_csv)
    record_run(RunRecord("run2", "resnet50", 384, 20, 9.0, 60.0, "0012345"), runs_csv)
    record_run(RunRecord("run1", "resnet50", 256, 5, 18.25, 8.5, "def5678", "Tesla T4"), runs_csv)
    assert runs_csv.read_text(encoding="utf-8").splitlines() == [
        "run,backbone,size,epochs,best_mae,gpu_minutes,commit,gpu",
        "run0,mean age per sex,,0,33.5,0.0,abc1234,",
        "run1,resnet50,256,5,18.25,8.5,def5678,Tesla T4",
        "run2,resnet50,384,20,9.0,60.0,0012345,",
    ]


def test_a_summary_file_survives_a_round_trip(tmp_path: Path) -> None:
    record = RunRecord("run1", "resnet50", 256, 5, 18.25, 8.5, "def5678")
    record.save(tmp_path / "summary.json")
    assert RunRecord.load(tmp_path / "summary.json") == record
