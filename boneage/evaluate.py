import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boneage.config import MachineConfig, RunConfig, load_machine_config
from boneage.data import TargetStats
from boneage.train import DEFAULT_MACHINE, Session, build_loaders, build_session, predict_months, predictions_table

AGE_BANDS = {"0-5 years": (0, 60), "5-10 years": (60, 120), "10-15 years": (120, 180), "15+ years": (180, math.inf)}
NORMAL_95 = 1.96


@dataclass(frozen=True)
class PairedDifference:
    """How much larger the first run's error is, in months, with the 95% range of that difference."""

    difference: float
    low: float
    high: float

    @property
    def is_tie(self) -> bool:
        return self.low <= 0 <= self.high


def signed_errors(predictions: pd.DataFrame) -> pd.Series:
    return predictions["predicted"] - predictions["boneage"]


def error_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Images, MAE and bias (positive = predicted too old) for everyone, each sex and each age band, in months."""
    male, months = predictions["male"], predictions["boneage"]
    groups = {"all": male.notna(), "girls": ~male, "boys": male}
    groups |= {name: (months >= low) & (months < high) for name, (low, high) in AGE_BANDS.items()}
    errors = signed_errors(predictions)
    rows = [
        {"group": name, "images": int(chosen.sum()), "mae": errors[chosen].abs().mean(), "bias": errors[chosen].mean()}
        for name, chosen in groups.items()
    ]
    return pd.DataFrame(rows).set_index("group")


def worst_cases(predictions: pd.DataFrame, count: int) -> pd.DataFrame:
    order = signed_errors(predictions).abs().sort_values(ascending=False, kind="stable").index
    return predictions.loc[order[:count]].reset_index(drop=True)


def compare_runs(first: pd.DataFrame, second: pd.DataFrame) -> PairedDifference:
    """Compare two runs image by image. Both must have predicted the same images."""
    pairs = first.merge(second, on="id", validate="one_to_one", suffixes=("_first", "_second"))
    if not len(pairs) == len(first) == len(second):
        raise ValueError("The two runs did not predict the same images")
    gaps = (pairs["predicted_first"] - pairs["boneage_first"]).abs()
    gaps -= (pairs["predicted_second"] - pairs["boneage_second"]).abs()
    margin = NORMAL_95 * gaps.std(ddof=1) / math.sqrt(len(gaps))
    return PairedDifference(gaps.mean(), gaps.mean() - margin, gaps.mean() + margin)


def load_checkpoint(path: Path, device: torch.device) -> tuple[Session, RunConfig, TargetStats]:
    state = torch.load(path, map_location=device, weights_only=True)
    run = RunConfig(**state["run"])
    session = build_session(run, device, pretrained=False)
    session.model.load_state_dict(state["model"])
    return session, run, TargetStats(**state["target_stats"])


def predict_internal_fold(checkpoint: Path, machine: MachineConfig, device: torch.device) -> pd.DataFrame:
    session, run, stats = load_checkpoint(checkpoint, device)
    _, val_loader = build_loaders(run, machine, stats, pin_memory=False)
    predicted: np.ndarray = predict_months(session, val_loader, stats)
    return predictions_table(val_loader.dataset, predicted)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a checkpoint on the internal validation fold.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--machine", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()
    machine = load_machine_config(arguments.machine)
    predictions = predict_internal_fold(arguments.checkpoint, machine, torch.device(arguments.device))
    print(error_table(predictions).round(2).to_string())


if __name__ == "__main__":
    main()
