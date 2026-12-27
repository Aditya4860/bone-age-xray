import argparse
import hashlib
import tarfile
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from boneage.config import ImageSource, PrepConfig, load_prep_config
from boneage.data import read_grayscale

DEFAULT_CONFIG = Path("configs/prep.yaml")
MANIFEST_NAME = "manifest.csv"
CONTACT_SHEET_NAME = "contact_sheet.png"
ARCHIVE_SEARCH_DEPTH = 4
SHEET_TILE = 256
SHEET_GAP = 8
SHEET_GAP_GREY = 160
SHEET_TEXT_GREY = 255


def pad_to_square(image: np.ndarray) -> np.ndarray:
    height, width = image.shape
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    bottom, right = side - height - top, side - width - left
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)


def resize_square(square: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)


def apply_clahe(image: np.ndarray, clip_limit: float, grid: int) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid)).apply(image)


def pixel_hash(image: np.ndarray) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def find_images(source: ImageSource) -> list[Path]:
    """List a source's PNGs by file name. Label files are never opened."""
    root = next((root for root in source.roots if root.is_dir()), None)
    if root is None:
        raise FileNotFoundError(f"{source.name}: none of these folders exist: {[str(root) for root in source.roots]}")
    paths = sorted((root / source.subdir).rglob("*.png"), key=lambda path: int(path.stem))
    if len(paths) != source.expected_count:
        raise ValueError(f"{source.name}: expected {source.expected_count} images in {root}, found {len(paths)}")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError(f"{source.name}: some image ids appear more than once in {root}")
    return paths


def size_folder(size: int, clahe: bool) -> str:
    return f"{size}_clahe" if clahe else str(size)


def cache_image(path: Path, source_name: str, config: PrepConfig) -> list[dict[str, object]]:
    square = pad_to_square(read_grayscale(path))
    rows = []
    for size in config.sizes:
        resized = resize_square(square, size)
        if config.clahe:
            resized = apply_clahe(resized, config.clahe_clip_limit, config.clahe_grid)
        target = config.cache_dir / size_folder(size, config.clahe) / source_name / path.name
        if not cv2.imwrite(str(target), resized):
            raise OSError(f"Cannot write image: {target}")
        rows.append({"source": source_name, "size": size, "id": int(path.stem), "sha256": pixel_hash(resized)})
    return rows


def build_cache(config: PrepConfig) -> pd.DataFrame:
    """Write every image at every size and return the manifest, one row per written file."""
    listed = {source.name: find_images(source) for source in config.sources}
    rows: list[dict[str, object]] = []
    for name, paths in listed.items():
        for size in config.sizes:
            (config.cache_dir / size_folder(size, config.clahe) / name).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(config.threads) as pool:
            for image_rows in pool.map(partial(cache_image, source_name=name, config=config), paths):
                rows.extend(image_rows)
    return pd.DataFrame(rows).sort_values(["source", "size", "id"], ignore_index=True)


def pack_folder(cache_dir: Path, folder: Path, archive: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w") as tar:
        for path in sorted((cache_dir / folder).glob("*.png")):
            tar.add(path, arcname=(folder / path.name).as_posix())


def unpack_archive(archive: Path, cache_dir: Path) -> None:
    """Restore an archive into `cache_dir`, giving `<size>/<source>/<id>.png`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(cache_dir, filter="data")


def find_archive(root: Path, name: str) -> Path:
    """Find an archive by name up to four folders below `root`, because Kaggle does not document its mount paths."""
    for depth in range(ARCHIVE_SEARCH_DEPTH + 1):
        matches = sorted(root.glob("*/" * depth + name))
        if matches:
            return matches[0]
    folders = [path.as_posix() for depth in range(1, ARCHIVE_SEARCH_DEPTH) for path in sorted(root.glob("*/" * depth))]
    raise FileNotFoundError(f"{name} is not under {root}. Folders there: {folders}")


def cached_folder(source_name: str, size: int, cache_dir: Path, archive_root: Path | None) -> Path:
    """Return the folder of cached images, first unpacking this source's archive if the folder does not exist."""
    folder = cache_dir / str(size) / source_name
    if archive_root is not None and not folder.is_dir():
        unpack_archive(find_archive(archive_root, f"{source_name}_{size}.tar"), cache_dir)
    return folder


def archive_images(archive: Path) -> Iterator[tuple[int, bytes]]:
    with tarfile.open(archive) as tar:
        for member in tar:
            content = tar.extractfile(member)
            if content is not None:
                yield int(Path(member.name).stem), content.read()


def folder_images(folder: Path) -> Iterator[tuple[int, bytes]]:
    for path in folder.glob("*.png"):
        yield int(path.stem), path.read_bytes()


def verify_images(images: Iterable[tuple[int, bytes]], expected_hashes: dict[int, str], size: int) -> int:
    """Decode every saved image and check it against the manifest. Returns the number checked."""
    remaining = dict(expected_hashes)
    for image_id, content in images:
        pixels = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_UNCHANGED)
        if pixels is None or pixels.shape != (size, size) or pixels.dtype != np.uint8:
            raise ValueError(f"Image {image_id} is unreadable or is not {size}x{size} 8-bit grayscale")
        if remaining.pop(image_id, None) != pixel_hash(pixels):
            raise ValueError(f"Image {image_id} is not in the manifest or differs from it")
    if remaining:
        raise ValueError(f"{len(remaining)} images from the manifest are missing")
    return len(expected_hashes)


def save_and_verify(manifest: pd.DataFrame, config: PrepConfig) -> None:
    for (source_name, size), group in manifest.groupby(["source", "size"]):
        folder = Path(size_folder(size, config.clahe)) / source_name
        expected = dict(zip(group["id"], group["sha256"], strict=True))
        if config.archive_dir is None:
            checked, place = verify_images(folder_images(config.cache_dir / folder), expected, size), folder
        else:
            place = config.archive_dir / f"{source_name}_{folder.parts[0]}.tar"
            pack_folder(config.cache_dir, folder, place)
            checked = verify_images(archive_images(place), expected, size)
        print(f"{place}: {checked} images verified", flush=True)


def make_contact_sheet(folder: Path, image_ids: list[int], captions: list[str] | None = None) -> np.ndarray:
    """Tile images into one grid. Each tile shows its caption, or its id when there are no captions."""
    texts = captions or [str(image_id) for image_id in image_ids]
    columns = int(np.ceil(np.sqrt(len(image_ids))))
    lines = int(np.ceil(len(image_ids) / columns))
    step = SHEET_TILE + SHEET_GAP
    sheet = np.full((lines * step + SHEET_GAP, columns * step + SHEET_GAP), SHEET_GAP_GREY, dtype=np.uint8)
    for position, (image_id, text) in enumerate(zip(image_ids, texts, strict=True)):
        line, column = divmod(position, columns)
        tile = resize_square(read_grayscale(folder / f"{image_id}.png"), SHEET_TILE)
        for grey, thickness in ((0, 3), (SHEET_TEXT_GREY, 1)):
            cv2.putText(tile, text, (6, SHEET_TILE - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, grey, thickness)
        top, left = SHEET_GAP + line * step, SHEET_GAP + column * step
        sheet[top : top + SHEET_TILE, left : left + SHEET_TILE] = tile
    return sheet


def write_reports(manifest: pd.DataFrame, config: PrepConfig) -> None:
    config.report_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(config.report_dir / MANIFEST_NAME, index=False, lineterminator="\n")
    ids = manifest.loc[manifest["source"] == config.contact_sheet_source, "id"].drop_duplicates()
    count = min(config.contact_sheet_images, len(ids))
    chosen = sorted(int(image_id) for image_id in ids.sample(count, random_state=config.seed))
    folder = config.cache_dir / size_folder(max(config.sizes), config.clahe) / config.contact_sheet_source
    cv2.imwrite(str(config.report_dir / CONTACT_SHEET_NAME), make_contact_sheet(folder, chosen))


def run(config: PrepConfig) -> pd.DataFrame:
    cv2.setNumThreads(1)
    started = time.perf_counter()
    manifest = build_cache(config)
    print(f"{len(manifest)} files written in {time.perf_counter() - started:.0f} s", flush=True)
    save_and_verify(manifest, config)
    write_reports(manifest, config)
    print(f"finished in {time.perf_counter() - started:.0f} s", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Pad, resize and cache the X-rays.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--size", type=int, action="append", help="overrides the sizes in the config")
    parser.add_argument("--clahe", action="store_true", help="even out contrast; saved in separate folders")
    arguments = parser.parse_args()
    config = load_prep_config(arguments.config)
    run(
        replace(
            config,
            sizes=tuple(arguments.size) if arguments.size else config.sizes,
            clahe=config.clahe or arguments.clahe,
        )
    )


if __name__ == "__main__":
    main()
