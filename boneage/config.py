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


@dataclass(frozen=True)
class ImageSource:
    """A named set of images. `roots` are tried in order, and the first that exists is used."""

    name: str
    roots: tuple[Path, ...]
    subdir: str
    expected_count: int


@dataclass(frozen=True)
class PrepConfig:
    sources: tuple[ImageSource, ...]
    sizes: tuple[int, ...]
    cache_dir: Path
    archive_dir: Path | None
    report_dir: Path
    threads: int
    clahe: bool
    clahe_clip_limit: float
    clahe_grid: int
    contact_sheet_source: str
    contact_sheet_images: int
    seed: int


def load_prep_config(path: Path) -> PrepConfig:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PrepConfig(
        sources=tuple(
            ImageSource(
                name=str(source["name"]),
                roots=tuple(Path(root) for root in source["roots"]),
                subdir=str(source["subdir"]),
                expected_count=int(source["expected_count"]),
            )
            for source in values["sources"]
        ),
        sizes=tuple(int(size) for size in values["sizes"]),
        cache_dir=Path(values["cache_dir"]),
        archive_dir=Path(values["archive_dir"]) if values["archive_dir"] else None,
        report_dir=Path(values["report_dir"]),
        threads=int(values["threads"]),
        clahe=bool(values["clahe"]),
        clahe_clip_limit=float(values["clahe_clip_limit"]),
        clahe_grid=int(values["clahe_grid"]),
        contact_sheet_source=str(values["contact_sheet_source"]),
        contact_sheet_images=int(values["contact_sheet_images"]),
        seed=int(values["seed"]),
    )
