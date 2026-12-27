from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from boneage.config import ImageSource, PrepConfig, load_prep_config
from boneage.data import BoneAgeDataset, TargetStats, read_grayscale
from boneage.preprocess import (
    build_cache,
    cached_folder,
    find_archive,
    find_images,
    folder_images,
    pad_to_square,
    resize_square,
    run,
    unpack_archive,
    verify_images,
)

REPO = Path(__file__).parents[1]
SIZES = (48, 64)
IMAGE_IDS = (7, 12, 105, 900)


def write_images(folder: Path, image_ids: tuple[int, ...]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for image_id in image_ids:
        height, width = rng.integers(90, 200, 2)
        cv2.imwrite(str(folder / f"{image_id}.png"), rng.integers(0, 256, (height, width), dtype=np.uint8))


@pytest.fixture
def config(tmp_path: Path) -> PrepConfig:
    write_images(tmp_path / "raw" / "images", IMAGE_IDS)
    (tmp_path / "raw" / "labels.csv").write_text("not,a,valid\nlabel file", encoding="utf-8")
    return PrepConfig(
        sources=(ImageSource("demo", (tmp_path / "missing", tmp_path / "raw"), ".", len(IMAGE_IDS)),),
        sizes=SIZES,
        cache_dir=tmp_path / "cache",
        archive_dir=None,
        report_dir=tmp_path / "report",
        threads=2,
        clahe=False,
        clahe_clip_limit=2.0,
        clahe_grid=8,
        contact_sheet_source="demo",
        contact_sheet_images=16,
        seed=42,
    )


@pytest.mark.parametrize("shape", [(300, 120), (120, 300), (201, 100), (150, 150)])
def test_padding_centres_the_image_and_adds_only_zeros(shape: tuple[int, int]) -> None:
    image = np.full(shape, 200, dtype=np.uint8)
    square = pad_to_square(image)
    side = max(shape)
    top, left = (side - shape[0]) // 2, (side - shape[1]) // 2
    assert square.shape == (side, side)
    assert (square[top : top + shape[0], left : left + shape[1]] == image).all()
    assert square.sum() == image.sum(dtype=np.int64)


@pytest.mark.parametrize("shape", [(1600, 1200), (1200, 1600)])
def test_resizing_keeps_the_aspect_ratio(shape: tuple[int, int]) -> None:
    resized = resize_square(pad_to_square(np.full(shape, 255, dtype=np.uint8)), 384)
    filled = resized > 127
    height, width = filled.any(axis=1).sum(), filled.any(axis=0).sum()
    assert resized.shape == (384, 384)
    assert resized.dtype == np.uint8
    assert height / width == pytest.approx(shape[0] / shape[1], rel=0.01)


def test_resizing_averages_pixels() -> None:
    blocks = np.array([[0, 100], [200, 40]], dtype=np.uint8)
    assert (resize_square(np.kron(blocks, np.ones((8, 8), dtype=np.uint8)), 2) == blocks).all()


def test_cache_holds_every_image_at_every_size(config: PrepConfig) -> None:
    manifest = build_cache(config)
    assert len(manifest) == len(IMAGE_IDS) * len(SIZES)
    for size in SIZES:
        for image_id in IMAGE_IDS:
            cached = cv2.imread(str(config.cache_dir / str(size) / "demo" / f"{image_id}.png"), cv2.IMREAD_UNCHANGED)
            assert cached.shape == (size, size)
            assert cached.dtype == np.uint8


def test_cached_pixels_are_the_padded_and_resized_original(config: PrepConfig) -> None:
    build_cache(config)
    original = read_grayscale(find_images(config.sources[0])[0])
    cached = read_grayscale(config.cache_dir / "64" / "demo" / f"{IMAGE_IDS[0]}.png")
    np.testing.assert_array_equal(cached, resize_square(pad_to_square(original), 64))


def test_clahe_changes_pixels_and_uses_its_own_folder(config: PrepConfig) -> None:
    plain = build_cache(config)
    evened = build_cache(replace(config, clahe=True))
    assert not set(plain["sha256"]) & set(evened["sha256"])
    assert {path.name for path in config.cache_dir.iterdir()} == {"48", "64", "48_clahe", "64_clahe"}


def test_repo_configs_leave_clahe_off() -> None:
    local = load_prep_config(REPO / "configs" / "prep.yaml")
    remote = load_prep_config(REPO / "configs" / "prep_kaggle.yaml")
    assert not local.clahe and not remote.clahe
    assert local.sizes == remote.sizes == (384, 512)
    assert [source.name for source in local.sources] == ["rsna_train"]
    assert {source.name: source.expected_count for source in remote.sources} == {"rsna_train": 12611, "rsna_val": 1425}
    assert remote.contact_sheet_source == "rsna_train"


def test_wrong_image_count_stops_the_run(config: PrepConfig) -> None:
    source = replace(config.sources[0], expected_count=len(IMAGE_IDS) + 1)
    with pytest.raises(ValueError, match="expected 5 images"):
        run(replace(config, sources=(source,)))
    assert not config.cache_dir.exists()


def test_missing_folder_is_reported(config: PrepConfig, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="demo"):
        find_images(replace(config.sources[0], roots=(tmp_path / "missing",)))


def test_archives_unpack_to_identical_files(config: PrepConfig, tmp_path: Path) -> None:
    run(replace(config, archive_dir=tmp_path / "archives"))
    archives = sorted((tmp_path / "archives").glob("*.tar"))
    assert [path.name for path in archives] == ["demo_48.tar", "demo_64.tar"]
    for archive in archives:
        unpack_archive(archive, tmp_path / "restored")
    originals = sorted(path.relative_to(config.cache_dir) for path in config.cache_dir.rglob("*.png"))
    assert originals == sorted(path.relative_to(tmp_path / "restored") for path in tmp_path.glob("restored/*/*/*.png"))
    for path in originals:
        assert (tmp_path / "restored" / path).read_bytes() == (config.cache_dir / path).read_bytes()


def test_verification_catches_missing_extra_and_changed_images(config: PrepConfig) -> None:
    manifest = build_cache(config)
    group = manifest[manifest["size"] == 48]
    expected = dict(zip(group["id"], group["sha256"], strict=True))
    folder = config.cache_dir / "48" / "demo"
    assert verify_images(folder_images(folder), expected, 48) == len(IMAGE_IDS)
    with pytest.raises(ValueError, match="missing"):
        verify_images(folder_images(folder), expected | {1: "0"}, 48)
    with pytest.raises(ValueError, match="not in the manifest"):
        verify_images(folder_images(folder), {key: value for key, value in expected.items() if key != 7}, 48)
    cv2.imwrite(str(folder / "7.png"), np.zeros((48, 48), dtype=np.uint8))
    with pytest.raises(ValueError, match="differs"):
        verify_images(folder_images(folder), expected, 48)


def test_reports_are_written(config: PrepConfig) -> None:
    manifest = run(config)
    pd.testing.assert_frame_equal(pd.read_csv(config.report_dir / "manifest.csv"), manifest)
    sheet = cv2.imread(str(config.report_dir / "contact_sheet.png"), cv2.IMREAD_GRAYSCALE)
    assert sheet.shape == (2 * 264 + 8, 2 * 264 + 8)


def test_dataset_reads_the_cache(config: PrepConfig) -> None:
    build_cache(config)
    labels = pd.DataFrame({"id": IMAGE_IDS, "boneage": [12, 60, 120, 180], "male": [True, False, True, False]})
    dataset = BoneAgeDataset(labels, config.cache_dir / "64" / "demo", TargetStats(mean=100.0, std=50.0))
    assert all(dataset[index][0].shape == (1, 64, 64) for index in range(len(dataset)))


@pytest.mark.parametrize("folder", [".", "boneage-prep", "notebooks/someone/boneage-prep", "a/b/c/d"])
def test_an_archive_is_found_wherever_it_is_mounted(folder: str, tmp_path: Path) -> None:
    archive = tmp_path / folder / "rsna_train_384.tar"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.touch()
    (archive.parent / "rsna_val_384.tar").touch()
    assert find_archive(tmp_path, "rsna_train_384.tar") == archive


def test_a_missing_archive_error_lists_the_folders_there(tmp_path: Path) -> None:
    (tmp_path / "somewhere" / "else").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="somewhere/else"):
        find_archive(tmp_path, "rsna_train_384.tar")


def test_the_cache_is_unpacked_only_when_it_is_not_there(config: PrepConfig, tmp_path: Path) -> None:
    run(replace(config, archive_dir=tmp_path / "input" / "prep"))
    fresh = tmp_path / "fresh"
    folder = cached_folder("demo", 48, fresh, tmp_path / "input")
    assert folder == fresh / "48" / "demo"
    assert sorted(path.name for path in fresh.rglob("*.png")) == sorted(f"{image_id}.png" for image_id in IMAGE_IDS)
    assert cached_folder("demo", 48, fresh, tmp_path / "nowhere") == folder
    assert cached_folder("demo", 64, tmp_path / "local", None) == tmp_path / "local" / "64" / "demo"
