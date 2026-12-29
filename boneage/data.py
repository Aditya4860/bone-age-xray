import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from boneage.config import DataConfig, load_data_config

DEFAULT_CONFIG = Path("configs/data.yaml")
TRAIN_FOLD = "train"
VAL_FOLD = "val"
MAX_PIXEL = 255.0


@dataclass(frozen=True)
class TargetStats:
    mean: float
    std: float

    def standardise(self, months: float) -> float:
        return (months - self.mean) / self.std

    def to_months(self, standardised: float) -> float:
        return standardised * self.std + self.mean

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> "TargetStats":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def load_labels(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path, dtype={"id": "int64", "boneage": "int64", "male": "bool"})


def make_split(labels: pd.DataFrame, val_fraction: float, age_bin_months: int, seed: int) -> pd.DataFrame:
    """Assign every id to one fold, stratified by sex and bone age bin, in the order of `labels`."""
    strata = labels["male"].astype(str) + "_" + (labels["boneage"] // age_bin_months).astype(str)
    _, val_ids = train_test_split(labels["id"], test_size=val_fraction, random_state=seed, stratify=strata)
    folds = np.where(labels["id"].isin(val_ids), VAL_FOLD, TRAIN_FOLD)
    return pd.DataFrame({"id": labels["id"].to_numpy(), "fold": folds})


def select_fold(labels: pd.DataFrame, split: pd.DataFrame, fold: str) -> pd.DataFrame:
    ids = split.loc[split["fold"] == fold, "id"]
    return labels[labels["id"].isin(ids)].reset_index(drop=True)


def compute_target_stats(train_labels: pd.DataFrame) -> TargetStats:
    ages = train_labels["boneage"].to_numpy(dtype=np.float64)
    return TargetStats(mean=float(ages.mean()), std=float(ages.std()))


def read_image(path: Path, mode: int) -> np.ndarray:
    """Decode from memory, because OpenCV cannot open paths with non-English letters on Windows."""
    content = np.fromfile(path, np.uint8) if path.is_file() else np.empty(0, np.uint8)
    image = cv2.imdecode(content, mode) if content.size else None
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return image


def read_grayscale(path: Path) -> np.ndarray:
    return read_image(path, cv2.IMREAD_GRAYSCALE)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """Turn an HxWx1 array into the 1xHxW float tensor the network expects."""
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32))


class BoneAgeDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Yields a 1xHxW float image, sex as a (1,) tensor (1 = male) and the standardised bone age as a scalar.

    `transform` is called the albumentations way, on an HxWx1 uint8 image, and must return an HxWx1 array.
    Without a transform, pixels are scaled to the range 0 to 1.
    """

    def __init__(
        self,
        labels: pd.DataFrame,
        image_dir: Path,
        stats: TargetStats,
        transform: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.ids = labels["id"].to_numpy()
        self.male = labels["male"].to_numpy(dtype=np.float32)
        self.months = labels["boneage"].to_numpy(dtype=np.float64)
        self.image_dir = image_dir
        self.stats = stats
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = self._load_image(index)
        male = torch.tensor([self.male[index]], dtype=torch.float32)
        target = torch.tensor(self.stats.standardise(self.months[index]), dtype=torch.float32)
        return image, male, target

    def _load_image(self, index: int) -> torch.Tensor:
        pixels = read_grayscale(self.image_dir / f"{self.ids[index]}.png")[..., np.newaxis]
        return to_tensor(self.transform(image=pixels)["image"] if self.transform else pixels / MAX_PIXEL)


def write_split_files(config: DataConfig) -> tuple[pd.DataFrame, TargetStats]:
    labels = load_labels(config.train_csv)
    split = make_split(labels, config.val_fraction, config.age_bin_months, config.seed)
    stats = compute_target_stats(select_fold(labels, split, TRAIN_FOLD))
    config.split_csv.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(config.split_csv, index=False, lineterminator="\n")
    stats.save(config.target_stats_json)
    return split, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the internal train and validation split.")
    parser.add_argument("--make-split", action="store_true", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    config = load_data_config(parser.parse_args().config)
    split, stats = write_split_files(config)
    counts = split["fold"].value_counts()
    print(f"{config.split_csv}: {counts[TRAIN_FOLD]} train, {counts[VAL_FOLD]} val")
    print(f"{config.target_stats_json}: mean {stats.mean:.2f} months, std {stats.std:.2f} months")


if __name__ == "__main__":
    main()
