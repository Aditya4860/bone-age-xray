import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from boneage.config import load_machine_config
from boneage.evaluate import compare_runs, error_table, worst_cases
from boneage.figures import BLUE, FIGURE_DIR, FIGURE_DPI, INK, ORANGE, style_axis
from boneage.preprocess import cached_folder, make_contact_sheet
from boneage.train import DEFAULT_MACHINE, HISTORY_NAME, IMAGE_SOURCE, PREDICTIONS_NAME

SHEET_NAME = "worst_cases.png"
SHEET_IMAGES = 16
SHEET_SOURCE_SIZE = 384
MAE_TOLERANCE = 0.01
MAX_EPOCH_TICKS = 10


def load_predictions(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / PREDICTIONS_NAME)


def check_consistency(history: pd.DataFrame, predictions: pd.DataFrame) -> None:
    saved, recomputed = history["val_mae"].min(), error_table(predictions).loc["all", "mae"]
    if abs(saved - recomputed) > MAE_TOLERANCE:
        raise ValueError(f"The history says {saved:.3f} months but the saved predictions give {recomputed:.3f}")


def plot_learning_curve(history: pd.DataFrame, run: str) -> Figure:
    figure, axis = plt.subplots(figsize=(8, 4.2), layout="constrained")
    epochs = history["epoch"]
    axis.plot(epochs, history["train_mae"], color=BLUE, linewidth=2, label="Training images (augmented)")
    axis.plot(epochs, history["val_mae"], color=ORANGE, linewidth=2, label="Validation images")
    best = history.loc[history["val_mae"].idxmin()]
    axis.plot(best["epoch"], best["val_mae"], "o", color=ORANGE, markersize=8, markeredgecolor="white")
    title = f"{run}: best validation error {best['val_mae']:.2f} months, at epoch {best['epoch']:.0f}"
    style_axis(axis, title, "Epoch", "Mean absolute error (months)")
    axis.set_ylim(bottom=0)
    axis.xaxis.set_major_locator(MaxNLocator(MAX_EPOCH_TICKS, integer=True))
    axis.legend(frameon=False, labelcolor=INK)
    return figure


def describe_comparison(run: str, other: str, predictions: pd.DataFrame, other_predictions: pd.DataFrame) -> str:
    result = compare_runs(predictions, other_predictions)
    verdict = "a tie" if result.is_tie else f"{run} is {'worse' if result.difference > 0 else 'better'}"
    span = f"95% range {result.low:+.2f} to {result.high:+.2f}"
    return f"{run} minus {other}: {result.difference:+.2f} months ({span}), {verdict}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Report on a finished run, using only the internal validation fold.")
    parser.add_argument("run")
    parser.add_argument("--against", action="append", default=[], help="an earlier run to compare with; repeatable")
    parser.add_argument("--machine", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    arguments = parser.parse_args()
    machine = load_machine_config(arguments.machine)
    run_dir = machine.output_dir / arguments.run
    history, predictions = pd.read_csv(run_dir / HISTORY_NAME), load_predictions(run_dir)
    check_consistency(history, predictions)

    print(error_table(predictions).round(2).to_string())
    for other in arguments.against:
        print(describe_comparison(arguments.run, other, predictions, load_predictions(machine.output_dir / other)))

    figure_path = arguments.figure_dir / f"{arguments.run}_learning_curve.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plot_learning_curve(history, arguments.run).savefig(figure_path, dpi=FIGURE_DPI)
    worst = worst_cases(predictions, SHEET_IMAGES)
    captions = [f"{row.id}: true {row.boneage:.0f}, pred {row.predicted:.0f}" for row in worst.itertuples(index=False)]
    folder = cached_folder(IMAGE_SOURCE, SHEET_SOURCE_SIZE, machine.cache_dir, machine.archive_root)
    sheet_path = run_dir / SHEET_NAME
    cv2.imwrite(str(sheet_path), make_contact_sheet(folder, worst["id"].tolist(), captions))
    print(f"wrote {figure_path} and {sheet_path}")


if __name__ == "__main__":
    main()
