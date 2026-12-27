from dataclasses import replace
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pytest

from boneage.config import RunConfig, load_run_config
from boneage.transforms import eval_transform, train_transform

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture
def config() -> RunConfig:
    return load_run_config(CONFIGS / "run1.yaml")


@pytest.fixture
def image() -> np.ndarray:
    pixels = np.random.default_rng(42).integers(0, 256, (512, 512, 1), dtype=np.uint8)
    pixels[:200] = 0
    return pixels


def names(pipeline: A.Compose) -> list[str]:
    return [type(step).__name__ for step in pipeline.transforms]


def test_eval_only_halves_and_normalises(config: RunConfig, image: np.ndarray) -> None:
    output = eval_transform(config)(image=image)["image"]
    halved = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)[..., np.newaxis]
    assert output.shape == (256, 256, 1)
    assert output.dtype == np.float32
    np.testing.assert_allclose(output, (halved / 255 - config.pixel_mean) / config.pixel_std, atol=1e-5)
    assert np.array_equal(output, eval_transform(config)(image=image)["image"])


def test_the_default_training_steps_have_no_flip_and_no_clahe(config: RunConfig) -> None:
    assert names(train_transform(config)) == ["Resize", "Affine", "RandomBrightnessContrast", "Normalize"]
    same_size = replace(config, image_size=512)
    assert names(train_transform(same_size)) == ["Affine", "RandomBrightnessContrast", "Normalize"]
    assert names(eval_transform(same_size)) == ["Normalize"]


def test_flip_is_for_training_only_and_clahe_is_for_both(config: RunConfig) -> None:
    changed = replace(config, horizontal_flip=True, clahe=True)
    assert "HorizontalFlip" in names(train_transform(changed))
    assert "CLAHE" in names(train_transform(changed))
    assert names(eval_transform(changed)) == ["Resize", "CLAHE", "Normalize"]


def test_augmentation_varies_and_repeats_with_the_seed(config: RunConfig, image: np.ndarray) -> None:
    pipeline = train_transform(config)
    first, second = pipeline(image=image)["image"], pipeline(image=image)["image"]
    assert not np.array_equal(first, second)
    pipeline.set_random_seed(config.seed)
    assert np.array_equal(first, pipeline(image=image)["image"])


def test_augmentation_keeps_the_hand_in_proportion(config: RunConfig) -> None:
    pipeline = train_transform(replace(config, brightness_limit=0.0, contrast_limit=0.0))
    disk = np.zeros((512, 512, 1), dtype=np.uint8)
    cv2.circle(disk, (256, 256), 150, 255, -1)
    background = -config.pixel_mean / config.pixel_std
    widths = []
    for _ in range(20):
        rows, columns = np.nonzero(pipeline(image=disk)["image"][..., 0] > background + 1)
        height, width = np.ptp(rows) + 1, np.ptp(columns) + 1
        assert abs(height - width) <= 3
        assert 150 * 0.89 <= width <= 150 * 1.11 + 2
        widths.append(width)
    assert max(widths) - min(widths) > 5
