import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from boneage.evaluate import AGE_BANDS, NORMAL_95, signed_errors

FIGURE_DIR = Path("results/figures")
FIGURE_DPI = 150
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
AGE_TICKS = range(0, 241, 24)
AGE_LABEL = "True bone age (months)"
TREND_WIDTH = 9.0
TREND_POINTS = 200
TREND_TRIM = 0.005


def style_axis(axis: Axes, title: str, x_label: str, y_label: str) -> None:
    axis.set_title(title, loc="left", color=INK)
    axis.set_xlabel(x_label, color=MUTED)
    axis.set_ylabel(y_label, color=MUTED)
    axis.tick_params(length=0, colors=MUTED)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.grid(axis="y", color=GRID)
    axis.set_axisbelow(True)


def smooth_trend(ages: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average the values around each age, giving closer ages more weight. The sparse ends are left out."""
    grid = np.linspace(*np.quantile(ages, [TREND_TRIM, 1 - TREND_TRIM]), TREND_POINTS)
    weights = np.exp(-0.5 * ((grid[:, None] - ages[None, :]) / TREND_WIDTH) ** 2)
    return grid, (weights @ values) / weights.sum(axis=1)


def plot_scatter(predictions: pd.DataFrame) -> Figure:
    figure, axis = plt.subplots(figsize=(6.4, 6.4), layout="constrained")
    ends = (min(AGE_TICKS), max(AGE_TICKS))
    axis.plot(ends, ends, color=MUTED, linewidth=1, linestyle="--", label="Perfect prediction")
    axis.scatter(
        predictions["boneage"], predictions["predicted"], s=14, color=BLUE, alpha=0.35, linewidth=0, label="One X-ray"
    )
    error = signed_errors(predictions).abs().mean()
    title = f"Predicted and true bone age, average error {error:.2f} months"
    style_axis(axis, title, AGE_LABEL, "Predicted bone age (months)")
    axis.set(xlim=ends, ylim=ends, xticks=AGE_TICKS, yticks=AGE_TICKS, aspect="equal")
    axis.legend(frameon=False, labelcolor=INK, loc="upper left")
    return figure


def plot_bias(predictions: pd.DataFrame) -> Figure:
    figure, axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ages, errors = predictions["boneage"].to_numpy(dtype=float), signed_errors(predictions).to_numpy()
    axis.axhline(0, color=MUTED, linewidth=1)
    axis.scatter(ages, errors, s=12, color=BLUE, alpha=0.25, linewidth=0, label="One X-ray")
    axis.plot(*smooth_trend(ages, errors), color=ORANGE, linewidth=2.5, label="Average around that age")
    style_axis(axis, "Error by true bone age", AGE_LABEL, "Predicted minus true (months)")
    axis.set(xlim=(min(AGE_TICKS), max(AGE_TICKS)), xticks=AGE_TICKS)
    axis.legend(frameon=False, labelcolor=INK, loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0.2, ncols=2)
    return figure


def plot_age_bands(predictions: pd.DataFrame) -> Figure:
    figure, axis = plt.subplots(figsize=(8, 4.2), layout="constrained")
    errors = signed_errors(predictions).abs()
    labels = []
    for position, (name, (low, high)) in enumerate(AGE_BANDS.items()):
        chosen = errors[(predictions["boneage"] >= low) & (predictions["boneage"] < high)]
        labels.append(f"{name}\n{len(chosen):,} X-rays")
        if len(chosen) < 2:
            continue
        margin = NORMAL_95 * chosen.std(ddof=1) / math.sqrt(len(chosen))
        axis.bar(position, chosen.mean(), width=0.55, color=BLUE)
        axis.errorbar(position, chosen.mean(), yerr=margin, color=INK, linewidth=1.2, capsize=4)
        axis.annotate(
            f"{chosen.mean():.1f}",
            (position, chosen.mean() + margin),
            (0, 5),
            textcoords="offset points",
            ha="center",
            color=INK,
        )
    style_axis(axis, "Average error by age, with 95% range", "", "Mean absolute error (months)")
    axis.set_xticks(range(len(labels)), labels)
    axis.set_ylim(0, axis.get_ylim()[1] * 1.08)
    return figure


def write_figures(predictions: pd.DataFrame, name: str, folder: Path) -> list[Path]:
    """Draw the scatter, bias and age band figures. None of them shows an X-ray."""
    folder.mkdir(parents=True, exist_ok=True)
    plots = {"scatter": plot_scatter, "bias": plot_bias, "age_bands": plot_age_bands}
    paths = []
    for kind, plot in plots.items():
        path = folder / f"{name}_{kind}.png"
        figure = plot(predictions)
        figure.savefig(path, dpi=FIGURE_DPI)
        plt.close(figure)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the result figures from a file of predictions.")
    parser.add_argument("predictions", type=Path, help="for example outputs/final/scored_predictions.csv")
    parser.add_argument("--name", default="final", help="start of the figure file names")
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    arguments = parser.parse_args()
    for path in write_figures(pd.read_csv(arguments.predictions), arguments.name, arguments.figure_dir):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
