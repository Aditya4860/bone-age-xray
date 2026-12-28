import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from boneage.config import MachineConfig, load_machine_config
from boneage.data import VAL_FOLD, BoneAgeDataset, read_grayscale, select_fold
from boneage.evaluate import compare_runs
from boneage.gradcam import blur_within, find_hand
from boneage.preprocess import cached_folder
from boneage.train import (
    DEFAULT_MACHINE,
    IMAGE_SOURCE,
    load_checkpoint,
    load_labels_and_split,
    make_eval_loader,
    predict_months,
)
from boneage.transforms import eval_transform

SUMMARY_PATH = Path("results/marker_summary.json")
DECIMALS = 3
SEED = 42

HAND_REACH = 16
FILM_MARGIN = 9
MIN_FILM_PIXELS = 500
BRIGHT_PERCENTILE = 90
MARKER_LEVEL = 0.35
MIN_CONTRAST = 12
LETTER_GAP = 15
SIDE_LIMITS = (7, 170)
MIN_LONG_SIDE = 10
MIN_INK_PIXELS = 50
MIN_INK_SHARE = 0.08
BOX_PADDING = 5
PLACEMENT_TRIES = 60
MIN_EMPTY_SHARE = 0.95

ORIGINAL, NO_MARKERS, NO_EMPTY_FILM = "original", "without_markers", "without_empty_film"

Box = tuple[slice, slice]


@dataclass(frozen=True)
class Surroundings:
    """The film away from the hand, the boxes around its markers, and as many empty boxes of the same sizes."""

    film: np.ndarray
    markers: list[Box]
    empty: list[Box]


def covered(boxes: list[Box], shape: tuple[int, ...]) -> np.ndarray:
    area = np.zeros(shape, dtype=bool)
    for box in boxes:
        area[box] = True
    return area


def film_away_from(hand: np.ndarray, image: np.ndarray) -> np.ndarray:
    size = 2 * HAND_REACH + 1
    near = cv2.dilate(hand.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
    return (cv2.erode((image > 0).astype(np.uint8), np.ones((FILM_MARGIN, FILM_MARGIN))) > 0) & ~near


def find_markers(image: np.ndarray, hand: np.ndarray, film: np.ndarray) -> list[Box]:
    """Return a box around each group of bright letters on the film."""
    strength = np.percentile(image[hand], BRIGHT_PERCENTILE) - np.median(image[film])
    bright = film & (image > blur_within(image, film) + max(MIN_CONTRAST, MARKER_LEVEL * strength))
    joined = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((LETTER_GAP, LETTER_GAP)))
    boxes = []
    for left, top, width, height, _ in cv2.connectedComponentsWithStats(joined)[2][1:]:
        ink = bright[top : top + height, left : left + width]
        fits = SIDE_LIMITS[0] <= min(width, height) and MIN_LONG_SIDE <= max(width, height) <= SIDE_LIMITS[1]
        if fits and ink.sum() >= MIN_INK_PIXELS and ink.mean() >= MIN_INK_SHARE:
            rows = slice(max(top - BOX_PADDING, 0), top + height + BOX_PADDING)
            boxes.append((rows, slice(max(left - BOX_PADDING, 0), left + width + BOX_PADDING)))
    return boxes


def place_empty_boxes(markers: list[Box], film: np.ndarray) -> list[Box]:
    """Find a random spot of empty film for a box of each marker's size. Boxes without a spot are left out."""
    rng = np.random.default_rng(SEED)
    empty = film & ~covered(markers, film.shape)
    placed = []
    for rows, columns in markers:
        height, width = rows.stop - rows.start, columns.stop - columns.start
        for _ in range(PLACEMENT_TRIES):
            top, left = rng.integers(0, len(film) - height), rng.integers(0, len(film) - width)
            box = (slice(top, top + height), slice(left, left + width))
            if empty[box].mean() >= MIN_EMPTY_SHARE:
                placed.append(box)
                break
    return placed


def study(image: np.ndarray) -> Surroundings | None:
    """Return None unless the hand is clearly outlined, there is a marker, and every marker has an empty counterpart."""
    hand = find_hand(image)
    if hand is None:
        return None
    film = film_away_from(hand, image)
    if film.sum() < MIN_FILM_PIXELS:
        return None
    markers = find_markers(image, hand, film)
    empty = place_empty_boxes(markers, film)
    return Surroundings(film, markers, empty) if markers and len(empty) == len(markers) else None


def erase(image: np.ndarray, boxes: list[Box], surroundings: Surroundings) -> np.ndarray:
    """Paint the boxes with the smooth brightness of the empty film around them. The hand is never touched."""
    chosen = covered(boxes, image.shape) & surroundings.film
    source = surroundings.film & ~chosen & ~covered(surroundings.markers, image.shape)
    return np.where(chosen, blur_within(image, source), image).astype(np.uint8)


class EraseFirst:
    """Erases the markers, or the empty boxes, and then applies the usual transform."""

    def __init__(self, transform: Callable[..., dict[str, Any]], part: str) -> None:
        self.transform = transform
        self.part = part

    def __call__(self, image: np.ndarray) -> dict[str, Any]:
        pixels = image[..., 0]
        surroundings = study(pixels)
        erased = erase(pixels, getattr(surroundings, self.part), surroundings)
        return self.transform(image=erased[..., np.newaxis])


def predict_versions(checkpoint: Path, machine: MachineConfig, device: torch.device) -> tuple[pd.DataFrame, int]:
    """Predict each usable internal validation image as it is, without its markers, and without some empty film.

    Also returns how many images were left out because no comparison was possible.
    """
    session, run, stats = load_checkpoint(checkpoint, device)
    folder = cached_folder(IMAGE_SOURCE, run.cache_size, machine.cache_dir, machine.archive_root)
    labels = select_fold(*load_labels_and_split(machine), VAL_FOLD)
    with ThreadPoolExecutor() as pool:
        usable = [found is not None for found in pool.map(study, map(read_grayscale, paths(folder, labels)))]
    chosen = labels[usable].reset_index(drop=True)
    if chosen.empty:
        raise ValueError("No image has both a clear hand outline and a marker")
    usual = eval_transform(run)
    versions = {ORIGINAL: usual, NO_MARKERS: EraseFirst(usual, "markers"), NO_EMPTY_FILM: EraseFirst(usual, "empty")}
    copies = ConcatDataset([BoneAgeDataset(chosen, folder, stats, transform) for transform in versions.values()])
    months = predict_months(session, make_eval_loader(copies, run, machine, pin_memory=False), stats)
    parts = months.reshape(len(versions), len(chosen))
    return chosen.assign(**dict(zip(versions, parts, strict=True))), len(labels) - len(chosen)


def paths(folder: Path, labels: pd.DataFrame) -> list[Path]:
    return [folder / f"{image_id}.png" for image_id in labels["id"]]


def describe_shift(table: pd.DataFrame, version: str) -> dict[str, float]:
    shift = (table[version] - table[ORIGINAL]).abs()
    values = {"mean": shift.mean(), "95_percent_below": shift.quantile(0.95), "largest": shift.max()}
    return {name: round(float(value), DECIMALS) for name, value in values.items()}


def summarise_versions(table: pd.DataFrame, left_out: int) -> dict[str, object]:
    """Summarise in months how far predictions move, and how the error changes, when parts of the film are erased."""
    scored = {name: table[["id", "boneage"]].assign(predicted=table[name]) for name in (ORIGINAL, NO_MARKERS)}
    change = compare_runs(scored[NO_MARKERS], scored[ORIGINAL])
    errors = {name: (table[name] - table["boneage"]).abs().mean() for name in scored}
    return {
        "images": len(table),
        "left_out": left_out,
        "prediction_moves_without_markers": describe_shift(table, NO_MARKERS),
        "prediction_moves_without_empty_film": describe_shift(table, NO_EMPTY_FILM),
        "mae": {name: round(float(error), DECIMALS) for name, error in errors.items()},
        "mae_change": {
            "difference": round(change.difference, DECIMALS),
            "low": round(change.low, DECIMALS),
            "high": round(change.high, DECIMALS),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure how much the letter markers beside the hand affect a model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--machine", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    arguments = parser.parse_args()
    machine, device = load_machine_config(arguments.machine), torch.device(arguments.device)
    table, left_out = predict_versions(arguments.checkpoint, machine, device)
    summary = {"run": arguments.checkpoint.parent.name} | summarise_versions(table, left_out)
    arguments.summary.parent.mkdir(parents=True, exist_ok=True)
    arguments.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
