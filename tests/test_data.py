from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from boneage.config import DataConfig, load_data_config
from boneage.data import (
    TRAIN_FOLD,
    VAL_FOLD,
    BoneAgeDataset,
    TargetStats,
    compute_target_stats,
    load_labels,
    make_split,
    read_grayscale,
    select_fold,
    write_split_files,
)

SEED = 42
VAL_FRACTION = 0.1
AGE_BIN_MONTHS = 12
IMAGE_HEIGHT = 40
IMAGE_WIDTH = 30


def synthetic_labels(count: int) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    return pd.DataFrame(
        {
            "id": rng.permutation(np.arange(1000, 1000 + count)),
            "boneage": rng.integers(24, 200, count),
            "male": rng.random(count) < 0.55,
        }
    )


@pytest.fixture
def labels() -> pd.DataFrame:
    return synthetic_labels(3000)


@pytest.fixture
def split(labels: pd.DataFrame) -> pd.DataFrame:
    return make_split(labels, VAL_FRACTION, AGE_BIN_MONTHS, SEED)


@pytest.fixture
def few_labels() -> pd.DataFrame:
    return synthetic_labels(6)


@pytest.fixture
def image_dir(tmp_path: Path, few_labels: pd.DataFrame) -> Path:
    rng = np.random.default_rng(SEED)
    for image_id in few_labels["id"]:
        pixels = rng.integers(0, 256, (IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / f"{image_id}.png"), pixels)
    return tmp_path


def test_every_id_is_in_exactly_one_fold(labels: pd.DataFrame, split: pd.DataFrame) -> None:
    assert split["id"].is_unique
    assert set(split["id"]) == set(labels["id"])
    assert set(split["fold"]) == {TRAIN_FOLD, VAL_FOLD}
    assert (split["fold"] == VAL_FOLD).sum() == len(labels) * VAL_FRACTION


def test_split_holds_only_ids_and_folds(split: pd.DataFrame) -> None:
    assert list(split.columns) == ["id", "fold"]


def test_split_depends_only_on_the_seed(labels: pd.DataFrame, split: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(split, make_split(labels, VAL_FRACTION, AGE_BIN_MONTHS, SEED))
    assert not split.equals(make_split(labels, VAL_FRACTION, AGE_BIN_MONTHS, SEED + 1))


def test_folds_have_the_same_sex_and_age_mix(labels: pd.DataFrame, split: pd.DataFrame) -> None:
    group = labels["male"].astype(str) + "_" + (labels["boneage"] // AGE_BIN_MONTHS).astype(str)
    is_val = split["fold"] == VAL_FOLD
    expected = group.value_counts() * VAL_FRACTION
    actual = group[is_val].value_counts().reindex(expected.index, fill_value=0)
    assert (actual - expected).abs().max() <= 1


def test_target_stats_ignore_validation_ages(labels: pd.DataFrame, split: pd.DataFrame) -> None:
    changed = labels.copy()
    changed.loc[split["fold"] == VAL_FOLD, "boneage"] = 999
    original_stats = compute_target_stats(select_fold(labels, split, TRAIN_FOLD))
    assert compute_target_stats(select_fold(changed, split, TRAIN_FOLD)) == original_stats
    assert compute_target_stats(changed) != original_stats


def test_target_stats_survive_saving(tmp_path: Path) -> None:
    stats = TargetStats(mean=127.3, std=41.2)
    stats.save(tmp_path / "stats.json")
    assert TargetStats.load(tmp_path / "stats.json") == stats


def test_dataset_length_shapes_and_types(few_labels: pd.DataFrame, image_dir: Path) -> None:
    dataset = BoneAgeDataset(few_labels, image_dir, compute_target_stats(few_labels))
    image, male, target = dataset[0]
    assert len(dataset) == len(few_labels)
    assert image.shape == (1, IMAGE_HEIGHT, IMAGE_WIDTH)
    assert male.shape == (1,)
    assert target.shape == ()
    assert image.dtype == male.dtype == target.dtype == torch.float32


def test_dataset_items_match_their_row(few_labels: pd.DataFrame, image_dir: Path) -> None:
    stats = compute_target_stats(few_labels)
    dataset = BoneAgeDataset(few_labels, image_dir, stats)
    for index, row in few_labels.iterrows():
        image, male, target = dataset[index]
        stored = read_grayscale(image_dir / f"{row['id']}.png")
        np.testing.assert_allclose(image[0].numpy(), stored / 255, atol=1e-6)
        assert male.item() == float(row["male"])
        assert stats.to_months(target.item()) == pytest.approx(row["boneage"], abs=1e-3)


def test_dataset_applies_the_transform(few_labels: pd.DataFrame, image_dir: Path) -> None:
    transform = A.Normalize(mean=(0.5,), std=(0.25,))
    stats = compute_target_stats(few_labels)
    plain = BoneAgeDataset(few_labels, image_dir, stats)[0][0]
    transformed = BoneAgeDataset(few_labels, image_dir, stats, transform)[0][0]
    torch.testing.assert_close(transformed, (plain - 0.5) / 0.25, atol=1e-5, rtol=0)


def test_loader_batches_have_model_shapes(few_labels: pd.DataFrame, image_dir: Path) -> None:
    dataset = BoneAgeDataset(few_labels, image_dir, compute_target_stats(few_labels))
    images, male, targets = next(iter(DataLoader(dataset, batch_size=4)))
    assert images.shape == (4, 1, IMAGE_HEIGHT, IMAGE_WIDTH)
    assert male.shape == (4, 1)
    assert targets.shape == (4,)


def test_missing_image_is_reported(few_labels: pd.DataFrame, tmp_path: Path) -> None:
    dataset = BoneAgeDataset(few_labels, tmp_path, compute_target_stats(few_labels))
    with pytest.raises(FileNotFoundError):
        dataset[0]


def test_write_split_files_round_trip(labels: pd.DataFrame, tmp_path: Path) -> None:
    labels.to_csv(tmp_path / "labels.csv", index=False)
    config = DataConfig(
        train_csv=tmp_path / "labels.csv",
        train_image_dir=tmp_path,
        split_csv=tmp_path / "splits" / "split.csv",
        target_stats_json=tmp_path / "results" / "stats.json",
        val_fraction=VAL_FRACTION,
        age_bin_months=AGE_BIN_MONTHS,
        seed=SEED,
    )
    split, stats = write_split_files(config)
    pd.testing.assert_frame_equal(pd.read_csv(config.split_csv), split)
    pd.testing.assert_frame_equal(load_labels(config.train_csv), labels)
    assert TargetStats.load(config.target_stats_json) == stats


def test_repo_data_config_loads() -> None:
    config = load_data_config(Path(__file__).parents[1] / "configs" / "data.yaml")
    assert config.seed == SEED
    assert config.val_fraction == VAL_FRACTION
    assert config.age_bin_months == AGE_BIN_MONTHS
