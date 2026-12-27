import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from boneage.config import load_data_config
from boneage.data import DEFAULT_CONFIG, TRAIN_FOLD, VAL_FOLD, load_labels, select_fold
from boneage.runlog import DEFAULT_RUNS_CSV, RunRecord, current_commit, record_run

RUN_NAME = "run0"
METHOD = "mean age per sex"
MAE_DECIMALS = 3


def mean_age_by_sex(train_labels: pd.DataFrame) -> dict[bool, float]:
    return {bool(male): float(age) for male, age in train_labels.groupby("male")["boneage"].mean().items()}


def predict_mean_age(labels: pd.DataFrame, age_by_sex: dict[bool, float]) -> np.ndarray:
    return labels["male"].map(age_by_sex).to_numpy(dtype=np.float64)


def absolute_errors(labels: pd.DataFrame, predicted_months: np.ndarray) -> np.ndarray:
    return np.abs(predicted_months - labels["boneage"].to_numpy(dtype=np.float64))


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the mean-age-per-sex baseline on the internal validation fold.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runs-csv", type=Path, default=DEFAULT_RUNS_CSV)
    arguments = parser.parse_args()
    config = load_data_config(arguments.config)
    labels, split = load_labels(config.train_csv), pd.read_csv(config.split_csv)
    age_by_sex = mean_age_by_sex(select_fold(labels, split, TRAIN_FOLD))
    val_labels = select_fold(labels, split, VAL_FOLD)
    errors = absolute_errors(val_labels, predict_mean_age(val_labels, age_by_sex))
    male = val_labels["male"].to_numpy()
    print(f"mean training age: boys {age_by_sex[True]:.2f}, girls {age_by_sex[False]:.2f} months")
    print(f"MAE on {len(errors)} images: {errors.mean():.2f} months", end=" ")
    print(f"(boys {errors[male].mean():.2f}, girls {errors[~male].mean():.2f})")
    record_run(
        RunRecord(RUN_NAME, METHOD, None, 0, round(float(errors.mean()), MAE_DECIMALS), 0.0, current_commit()),
        arguments.runs_csv,
    )


if __name__ == "__main__":
    main()
