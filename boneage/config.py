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


@dataclass(frozen=True)
class RunConfig:
    """Settings of one run. `chunk_size` splits each batch to fit a small GPU; None processes it whole."""

    name: str
    backbone: str
    pretrained: bool
    use_sex: bool
    sex_dim: int
    hidden: int
    dropout: float
    image_size: int
    cache_size: int
    clahe: bool
    clahe_clip_limit: float
    clahe_grid: int
    pixel_mean: float
    pixel_std: float
    horizontal_flip: bool
    shift_limit: float
    scale_limit: float
    rotate_limit: float
    brightness_limit: float
    contrast_limit: float
    train_limit: int | None
    epochs: int
    warmup_epochs: int
    batch_size: int
    eval_batch_size: int
    learning_rate: float
    weight_decay: float
    grad_clip: float
    amp: bool
    seed: int
    chunk_size: int | None = None

    def __post_init__(self) -> None:
        if self.epochs <= self.warmup_epochs:
            raise ValueError(f"{self.name}: epochs must be greater than warmup_epochs")
        if self.image_size > self.cache_size:
            raise ValueError(f"{self.name}: image_size cannot be larger than cache_size")
        if self.chunk_size is not None and self.batch_size % self.chunk_size != 0:
            raise ValueError(f"{self.name}: batch_size must be a multiple of chunk_size")


def load_run_config(path: Path) -> RunConfig:
    """Load a run. Its `base` file, relative to the run's own folder, supplies every setting the run leaves out."""
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = yaml.safe_load((path.parent / values.pop("base")).read_text(encoding="utf-8"))
    return RunConfig(**(base | values))


@dataclass(frozen=True)
class MachineConfig:
    """Folders and worker count of one machine. `train_csv` lists candidates, and the first that exists is used.

    `archive_root` is searched for the image archives, or is None where the cache is already unpacked.
    `eval_batch_limit` caps the batches used for scoring, so they fit a small GPU. None leaves them to the run.
    """

    train_csv: tuple[Path, ...]
    split_csv: Path
    target_stats_json: Path
    cache_dir: Path
    archive_root: Path | None
    checkpoint_dir: Path
    output_dir: Path
    workers: int
    eval_batch_limit: int | None


def load_machine_config(path: Path) -> MachineConfig:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    return MachineConfig(
        train_csv=tuple(Path(candidate) for candidate in values["train_csv"]),
        split_csv=Path(values["split_csv"]),
        target_stats_json=Path(values["target_stats_json"]),
        cache_dir=Path(values["cache_dir"]),
        archive_root=Path(values["archive_root"]) if values["archive_root"] else None,
        checkpoint_dir=Path(values["checkpoint_dir"]),
        output_dir=Path(values["output_dir"]),
        workers=int(values["workers"]),
        eval_batch_limit=int(values["eval_batch_limit"]) if values["eval_batch_limit"] else None,
    )


@dataclass(frozen=True)
class View:
    """One fixed copy of an image, moved by a fraction of its size and scaled. The default is the original."""

    shift_x: float = 0.0
    shift_y: float = 0.0
    scale: float = 1.0


@dataclass(frozen=True)
class FinalConfig:
    """The final model, which averages every member run over every view, and the official set it is scored on.

    `frozen` stays false until the model is chosen. The official set cannot be scored before that.
    """

    frozen: bool
    members: tuple[str, ...]
    views: tuple[View, ...]
    official_csv: Path
    official_images: int
    output_dir: Path
    metrics_json: Path

    def __post_init__(self) -> None:
        if not self.members or len(set(self.members)) != len(self.members):
            raise ValueError("members must name at least one run, each only once")
        if not self.views or self.views[0] != View():
            raise ValueError("the first view must be the original image")


def load_final_config(path: Path) -> FinalConfig:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    return FinalConfig(
        frozen=values["frozen"] is True,
        members=tuple(values["members"]),
        views=tuple(View(**view) for view in values["views"]),
        official_csv=Path(values["official_csv"]),
        official_images=int(values["official_images"]),
        output_dir=Path(values["output_dir"]),
        metrics_json=Path(values["metrics_json"]),
    )
