from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from boneage.config import MachineConfig, RunConfig, load_machine_config, load_run_config
from boneage.data import TRAIN_FOLD, VAL_FOLD, compute_target_stats, select_fold

REPO = Path(__file__).parents[1]
IMAGE_SIZE = 64
TRAIN_IMAGES = 64
VAL_IMAGES = 16


@dataclass(frozen=True)
class Workspace:
    """A small training set on disk, where older hands are drawn larger, with matching run and machine configs."""

    root: Path
    run_yaml: Path
    machine_yaml: Path

    @property
    def run(self) -> RunConfig:
        return load_run_config(self.run_yaml)

    @property
    def machine(self) -> MachineConfig:
        return load_machine_config(self.machine_yaml)


def draw_hand(months: int, rng: np.random.Generator) -> np.ndarray:
    image = rng.integers(0, 30, (IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    cv2.circle(image, (IMAGE_SIZE // 2, IMAGE_SIZE // 2), 4 + months // 10, 200, -1)
    return image


def save_hand(path: Path) -> Path:
    cv2.imwrite(str(path), draw_hand(120, np.random.default_rng(42)))
    return path


def write_yaml(path: Path, values: dict[str, object]) -> Path:
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


def build_workspace(root: Path) -> Workspace:
    rng = np.random.default_rng(42)
    count = TRAIN_IMAGES + VAL_IMAGES
    labels = pd.DataFrame(
        {"id": np.arange(2000, 2000 + count), "boneage": rng.integers(12, 220, count), "male": rng.random(count) < 0.5}
    )
    split = pd.DataFrame({"id": labels["id"], "fold": [TRAIN_FOLD] * TRAIN_IMAGES + [VAL_FOLD] * VAL_IMAGES})
    image_dir = root / "cache" / str(IMAGE_SIZE) / "rsna_train"
    image_dir.mkdir(parents=True)
    for image_id, months in zip(labels["id"], labels["boneage"], strict=True):
        cv2.imwrite(str(image_dir / f"{image_id}.png"), draw_hand(int(months), rng))
    labels.to_csv(root / "labels.csv", index=False)
    split.to_csv(root / "split.csv", index=False)
    compute_target_stats(select_fold(labels, split, TRAIN_FOLD)).save(root / "stats.json")
    run_yaml = write_yaml(
        root / "run.yaml",
        {
            "base": (REPO / "configs" / "run_base.yaml").as_posix(),
            "name": "smoke",
            "backbone": "resnet18",
            "pretrained": False,
            "image_size": IMAGE_SIZE,
            "cache_size": IMAGE_SIZE,
            "epochs": 2,
            "batch_size": 8,
            "eval_batch_size": 16,
            "learning_rate": 0.001,
        },
    )
    machine_yaml = write_yaml(
        root / "machine.yaml",
        {
            "train_csv": [(root / "missing.csv").as_posix(), (root / "labels.csv").as_posix()],
            "split_csv": (root / "split.csv").as_posix(),
            "target_stats_json": (root / "stats.json").as_posix(),
            "cache_dir": (root / "cache").as_posix(),
            "archive_root": None,
            "checkpoint_dir": (root / "checkpoints").as_posix(),
            "output_dir": (root / "outputs").as_posix(),
            "workers": 0,
            "eval_batch_limit": None,
        },
    )
    return Workspace(root, run_yaml, machine_yaml)


@pytest.fixture
def make_workspace(tmp_path: Path) -> Callable[[str], Workspace]:
    return lambda name: build_workspace(tmp_path / name)


@pytest.fixture
def workspace(make_workspace: Callable[[str], Workspace]) -> Workspace:
    return make_workspace("workspace")
