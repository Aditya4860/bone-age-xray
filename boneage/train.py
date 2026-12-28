import argparse
import gc
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, get_worker_info

from boneage.config import MachineConfig, RunConfig, load_machine_config, load_run_config
from boneage.data import TRAIN_FOLD, VAL_FOLD, BoneAgeDataset, TargetStats, load_labels, select_fold
from boneage.model import BoneAgeNet, build_model
from boneage.preprocess import cached_folder
from boneage.runlog import RunRecord, current_commit
from boneage.transforms import eval_transform, train_transform

DEFAULT_MACHINE = Path("configs/machine_local.yaml")
IMAGE_SOURCE = "rsna_train"
LAST_NAME = "last.pt"
BEST_NAME = "best.pt"
HISTORY_NAME = "history.csv"
PREDICTIONS_NAME = "val_predictions.csv"
SUMMARY_NAME = "summary.json"
SEED_RANGE = 2**32
SECONDS_PER_MINUTE = 60
BYTES_PER_GB = 1024**3
DECIMALS = 3


@dataclass
class Session:
    model: BoneAgeNet
    optimizer: torch.optim.Optimizer
    scaler: torch.amp.GradScaler
    device: torch.device
    amp: bool


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(_: int) -> None:
    """Give each worker its own augmentations. Without this, all workers repeat the same random sequence."""
    cv2.setNumThreads(0)
    seed = torch.initial_seed() % SEED_RANGE
    seed_everything(seed)
    get_worker_info().dataset.transform.set_random_seed(seed)


def load_labels_and_split(machine: MachineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    csv_path = next((path for path in machine.train_csv if path.is_file()), None)
    if csv_path is None:
        raise FileNotFoundError(f"None of these label files exist: {[str(path) for path in machine.train_csv]}")
    return load_labels(csv_path), pd.read_csv(machine.split_csv)


def load_fold_labels(run: RunConfig, machine: MachineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels, split = load_labels_and_split(machine)
    train_labels = select_fold(labels, split, TRAIN_FOLD)
    if run.train_limit is not None:
        train_labels = train_labels.sample(run.train_limit, random_state=run.seed).reset_index(drop=True)
    return train_labels, select_fold(labels, split, VAL_FOLD)


def require_images(image_dir: Path, *folds: pd.DataFrame) -> None:
    present = {path.stem for path in image_dir.glob("*.png")}
    missing = [image_id for labels in folds for image_id in labels["id"] if str(image_id) not in present]
    if missing:
        raise FileNotFoundError(f"{len(missing)} labelled images are not in {image_dir}, for example {missing[:3]}")


def make_train_loader(dataset: BoneAgeDataset, run: RunConfig, workers: int, pin_memory: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=run.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=torch.Generator(),
    )


def make_eval_loader(dataset: Dataset, run: RunConfig, machine: MachineConfig, pin_memory: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=min(run.eval_batch_size, machine.eval_batch_limit or run.eval_batch_size),
        num_workers=machine.workers,
        pin_memory=pin_memory,
        persistent_workers=machine.workers > 0,
    )


def reseed_epoch(loader: DataLoader, run: RunConfig, epoch: int) -> None:
    """Make an epoch's randomness depend only on the seed and epoch number, so a resumed run repeats it exactly."""
    seed = run.seed + epoch
    seed_everything(seed)
    loader.generator.manual_seed(seed)
    loader.dataset.transform.set_random_seed(seed)


def learning_rate_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Rise linearly to 1 over the warm-up, then follow a cosine down to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


def accumulate_gradients(
    session: Session, image: torch.Tensor, male: torch.Tensor, target: torch.Tensor, chunk_size: int
) -> float:
    """Add up the gradients of the batch's mean L1 loss, one chunk at a time, and return that loss."""
    total = 0.0
    chunks = zip(image.split(chunk_size), male.split(chunk_size), target.split(chunk_size), strict=True)
    for chunk_image, chunk_male, chunk_target in chunks:
        with torch.autocast(session.device.type, enabled=session.amp):
            prediction = session.model(chunk_image, chunk_male)
        loss = nn.functional.l1_loss(prediction.float(), chunk_target, reduction="sum") / len(target)
        session.scaler.scale(loss).backward()
        total += loss.item()
    return total


def train_one_epoch(session: Session, loader: DataLoader, run: RunConfig, epoch: int) -> float:
    """Run one pass over the training images and return the mean L1 loss on the standardised target."""
    session.model.train()
    steps = len(loader)
    total_loss = 0.0
    for step, batch in enumerate(loader, start=(epoch - 1) * steps):
        image, male, target = (tensor.to(session.device, non_blocking=True) for tensor in batch)
        for group in session.optimizer.param_groups:
            group["lr"] = run.learning_rate * learning_rate_factor(step, run.warmup_epochs * steps, run.epochs * steps)
        session.optimizer.zero_grad(set_to_none=True)
        loss = accumulate_gradients(session, image, male, target, run.chunk_size or run.batch_size)
        if not math.isfinite(loss):
            raise FloatingPointError(f"{run.name}: the loss is {loss} at epoch {epoch}")
        session.scaler.unscale_(session.optimizer)
        nn.utils.clip_grad_norm_(session.model.parameters(), run.grad_clip)
        session.scaler.step(session.optimizer)
        session.scaler.update()
        total_loss += loss
    return total_loss / steps


@torch.inference_mode()
def predict_months(session: Session, loader: DataLoader, stats: TargetStats) -> np.ndarray:
    session.model.eval()
    outputs = []
    for image, male, _ in loader:
        with torch.autocast(session.device.type, enabled=session.amp):
            prediction = session.model(image.to(session.device), male.to(session.device))
        outputs.append(prediction.float().cpu().numpy())
    return stats.to_months(np.concatenate(outputs).astype(np.float64))


def save_atomically(state: dict[str, object], path: Path) -> None:
    """Write to a temporary file first, so a kill halfway through leaves the previous checkpoint intact."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def save_last(session: Session, run: RunConfig, history: list[dict[str, float]], path: Path) -> None:
    state = {
        "run": asdict(run),
        "history": history,
        "model": session.model.state_dict(),
        "optimizer": session.optimizer.state_dict(),
        "scaler": session.scaler.state_dict(),
    }
    save_atomically(state, path)


def save_best(session: Session, run: RunConfig, stats: TargetStats, row: dict[str, float], path: Path) -> None:
    state = {
        "run": asdict(run),
        "target_stats": asdict(stats),
        "epoch": row["epoch"],
        "val_mae": row["val_mae"],
        "commit": current_commit(),
        "model": session.model.state_dict(),
    }
    save_atomically(state, path)


def restore_last(session: Session, run: RunConfig, path: Path) -> list[dict[str, float]]:
    """Load the last checkpoint into the session and return the history of the finished epochs."""
    state = torch.load(path, map_location=session.device, weights_only=True)
    changed = sorted(name for name, value in asdict(run).items() if state["run"].get(name) != value)
    if changed:
        raise ValueError(f"{path} was saved with different settings for {changed}. Delete it or rename the run.")
    session.model.load_state_dict(state["model"])
    session.optimizer.load_state_dict(state["optimizer"])
    session.scaler.load_state_dict(state["scaler"])
    return state["history"]


def write_history(history: list[dict[str, float]], path: Path) -> None:
    pd.DataFrame(history).to_csv(path, index=False, lineterminator="\n")


def predictions_table(dataset: BoneAgeDataset, predicted_months: np.ndarray) -> pd.DataFrame:
    table = pd.DataFrame({"id": dataset.ids, "male": dataset.male == 1, "boneage": dataset.months})
    return table.assign(predicted=predicted_months.round(DECIMALS))


def summarise(run: RunConfig, history: list[dict[str, float]], device: torch.device) -> RunRecord:
    minutes = sum(row["seconds"] for row in history) / SECONDS_PER_MINUTE
    return RunRecord(
        run=run.name,
        backbone=run.backbone,
        size=run.image_size,
        epochs=len(history),
        best_mae=round(min(row["val_mae"] for row in history), DECIMALS),
        gpu_minutes=round(minutes, 1) if device.type == "cuda" else 0.0,
        commit=current_commit(),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "",
    )


def peak_memory_gb(device: torch.device) -> float:
    return torch.cuda.max_memory_allocated(device) / BYTES_PER_GB if device.type == "cuda" else 0.0


def build_loaders(
    run: RunConfig, machine: MachineConfig, stats: TargetStats, pin_memory: bool
) -> tuple[DataLoader, DataLoader]:
    train_labels, val_labels = load_fold_labels(run, machine)
    image_dir = cached_folder(IMAGE_SOURCE, run.cache_size, machine.cache_dir, machine.archive_root)
    require_images(image_dir, train_labels, val_labels)
    train_data = BoneAgeDataset(train_labels, image_dir, stats, train_transform(run))
    val_data = BoneAgeDataset(val_labels, image_dir, stats, eval_transform(run))
    return (
        make_train_loader(train_data, run, machine.workers, pin_memory),
        make_eval_loader(val_data, run, machine, pin_memory),
    )


def build_session(run: RunConfig, device: torch.device, pretrained: bool) -> Session:
    model = build_model(run, pretrained).to(device)
    amp = run.amp and device.type == "cuda"
    return Session(
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=run.learning_rate, weight_decay=run.weight_decay),
        scaler=torch.amp.GradScaler(device.type, enabled=amp),
        device=device,
        amp=amp,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[Session, RunConfig, TargetStats]:
    state = torch.load(path, map_location=device, weights_only=True)
    run = RunConfig(**state["run"])
    session = build_session(run, device, pretrained=False)
    session.model.load_state_dict(state["model"])
    return session, run, TargetStats(**state["target_stats"])


def release_unused_memory(device: torch.device) -> None:
    """Free cached GPU memory between training and validation, so a small card does not spill into system memory."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def reset_gpu_memory(device: torch.device) -> None:
    """Free what an earlier run in this process left behind and restart the peak memory count."""
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def run_epoch(
    session: Session, train_loader: DataLoader, val_loader: DataLoader, run: RunConfig, stats: TargetStats, epoch: int
) -> tuple[dict[str, float], np.ndarray]:
    """Train and validate for one epoch. Returns the history row and the validation predictions in months."""
    reseed_epoch(train_loader, run, epoch)
    started = time.perf_counter()
    train_loss = train_one_epoch(session, train_loader, run, epoch)
    train_seconds = time.perf_counter() - started
    release_unused_memory(session.device)
    predicted = predict_months(session, val_loader, stats)
    release_unused_memory(session.device)
    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_mae": train_loss * stats.std,
        "val_mae": float(np.abs(predicted - val_loader.dataset.months).mean()),
        "seconds": time.perf_counter() - started,
        "images_per_second": len(train_loader) * run.batch_size / train_seconds,
        "gpu_memory_gb": peak_memory_gb(session.device),
    }
    return row, predicted


def describe_epoch(row: dict[str, float], epochs: int) -> str:
    return (
        f"epoch {row['epoch']}/{epochs}: train MAE {row['train_mae']:.2f}, val MAE {row['val_mae']:.2f} months, "
        f"{row['seconds']:.0f} s, {row['images_per_second']:.0f} images/s, {row['gpu_memory_gb']:.1f} GB"
    )


def train(run: RunConfig, machine: MachineConfig, device: torch.device) -> RunRecord:
    """Train a run to its last epoch, continuing from `last.pt` when one exists."""
    checkpoint_dir, output_dir = machine.checkpoint_dir / run.name, machine.output_dir / run.name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    last_path = checkpoint_dir / LAST_NAME
    resuming = last_path.exists()
    torch.backends.cudnn.benchmark = device.type == "cuda"
    reset_gpu_memory(device)
    seed_everything(run.seed)

    stats = TargetStats.load(machine.target_stats_json)
    train_loader, val_loader = build_loaders(run, machine, stats, pin_memory=device.type == "cuda")
    session = build_session(run, device, pretrained=run.pretrained and not resuming)
    history = restore_last(session, run, last_path) if resuming else []
    if resuming:
        write_history(history, output_dir / HISTORY_NAME)
        print(f"{run.name}: resuming after epoch {len(history)}", flush=True)
    counts = f"{len(train_loader.dataset)} training and {len(val_loader.dataset)} validation images"
    print(f"{run.name}: {counts} on {device}", flush=True)

    for epoch in range(len(history) + 1, run.epochs + 1):
        row, predicted = run_epoch(session, train_loader, val_loader, run, stats, epoch)
        if row["val_mae"] < min((earlier["val_mae"] for earlier in history), default=math.inf):
            save_best(session, run, stats, row, checkpoint_dir / BEST_NAME)
            table = predictions_table(val_loader.dataset, predicted)
            table.to_csv(output_dir / PREDICTIONS_NAME, index=False, lineterminator="\n")
        history.append(row)
        save_last(session, run, history, last_path)
        write_history(history, output_dir / HISTORY_NAME)
        print(describe_epoch(row, run.epochs), flush=True)
    record = summarise(run, history, device)
    record.save(output_dir / SUMMARY_NAME)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one run.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--machine", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()
    run, machine = load_run_config(arguments.config), load_machine_config(arguments.machine)
    record = train(run, machine, torch.device(arguments.device))
    print(f"{record.run}: best val MAE {record.best_mae} months, {record.gpu_minutes} GPU minutes")


if __name__ == "__main__":
    main()
