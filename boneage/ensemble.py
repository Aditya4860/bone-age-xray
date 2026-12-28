from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from boneage.config import FinalConfig, MachineConfig, View
from boneage.data import BoneAgeDataset
from boneage.preprocess import cached_folder
from boneage.train import (
    BEST_NAME,
    load_checkpoint,
    make_eval_loader,
    predict_months,
    release_unused_memory,
    require_images,
)
from boneage.transforms import view_transform


def member_checkpoint(member: str, machine: MachineConfig) -> Path:
    return machine.checkpoint_dir / member / BEST_NAME


def column_name(member: str, view: int) -> str:
    return f"{member}_view{view}"


def predict_views(
    checkpoint: Path,
    labels: pd.DataFrame,
    source_name: str,
    views: tuple[View, ...],
    machine: MachineConfig,
    device: torch.device,
) -> list[pd.Series]:
    """Predict every image once per view. Returns one series of months per view, in the order of `labels`."""
    session, run, stats = load_checkpoint(checkpoint, device)
    folder = cached_folder(source_name, run.cache_size, machine.cache_dir, machine.archive_root)
    require_images(folder, labels)
    copies = ConcatDataset([BoneAgeDataset(labels, folder, stats, view_transform(run, view)) for view in views])
    months = predict_months(session, make_eval_loader(copies, run, machine, pin_memory=False), stats)
    return [pd.Series(part) for part in months.reshape(len(views), len(labels))]


def predict_members(
    config: FinalConfig, labels: pd.DataFrame, source_name: str, machine: MachineConfig, device: torch.device
) -> pd.DataFrame:
    """Return `id`, `male` and one column of predicted months for every member and view. Bone ages are not used."""
    table = labels[["id", "male"]].reset_index(drop=True)
    for member in config.members:
        checkpoint = member_checkpoint(member, machine)
        predicted = predict_views(
            checkpoint, table.assign(boneage=float("nan")), source_name, config.views, machine, device
        )
        table = table.assign(**{column_name(member, view): months for view, months in enumerate(predicted)})
        release_unused_memory(device)
        print(f"{member}: {len(table)} images, {len(config.views)} views each", flush=True)
    return table


def average_months(table: pd.DataFrame, members: tuple[str, ...], views: int) -> pd.Series:
    """Average the predictions of these members over their first `views` views."""
    return table[[column_name(member, view) for member in members for view in range(views)]].mean(axis=1)
