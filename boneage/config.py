from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class DataConfig:
    train_csv: Path
    train_image_dir: Path
    split_csv: Path
    target_stats_json: Path
    val_fraction: float
    age_bin_months: int
    seed: int


def load_data_config(path: Path) -> DataConfig:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    return DataConfig(
        train_csv=Path(values["train_csv"]),
        train_image_dir=Path(values["train_image_dir"]),
        split_csv=Path(values["split_csv"]),
        target_stats_json=Path(values["target_stats_json"]),
        val_fraction=float(values["val_fraction"]),
        age_bin_months=int(values["age_bin_months"]),
        seed=int(values["seed"]),
    )
