from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from boneage.figures import plot_age_bands, plot_bias, plot_scatter, smooth_trend, write_figures


@pytest.fixture
def predictions() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    ages = rng.uniform(65, 230, 300)
    return pd.DataFrame(
        {"id": range(300), "male": ages > 120, "boneage": ages, "predicted": ages + rng.normal(0, 7, 300)}
    )


def test_the_trend_follows_the_average_error() -> None:
    ages = np.linspace(10, 220, 2000)
    grid, flat = smooth_trend(ages, np.full(2000, 3.0))
    assert flat == pytest.approx(np.full(len(grid), 3.0))
    noise = np.random.default_rng(0).normal(0, 5, 2000)
    grid, trend = smooth_trend(ages, 10 - 0.1 * ages + noise)
    middle = (grid > 40) & (grid < 190)
    assert trend[middle] == pytest.approx(10 - 0.1 * grid[middle], abs=1.5)


def test_the_figures_show_the_right_numbers(predictions: pd.DataFrame) -> None:
    errors = (predictions["predicted"] - predictions["boneage"]).abs()
    assert f"{errors.mean():.2f} months" in plot_scatter(predictions).axes[0].get_title(loc="left")
    assert len(plot_bias(predictions).axes[0].collections[0].get_offsets()) == 300
    axis = plot_age_bands(predictions).axes[0]
    older = errors[predictions["boneage"] >= 180].mean()
    assert axis.patches[-1].get_height() == pytest.approx(older)


def test_an_empty_age_band_is_labelled_but_has_no_bar(predictions: pd.DataFrame) -> None:
    axis = plot_age_bands(predictions).axes[0]
    assert axis.get_xticklabels()[0].get_text() == "0-5 years\n0 X-rays"
    assert len(axis.patches) == 3


def test_all_figures_are_written(predictions: pd.DataFrame, tmp_path: Path) -> None:
    paths = write_figures(predictions, "final", tmp_path / "figures")
    assert [path.name for path in paths] == ["final_scatter.png", "final_bias.png", "final_age_bands.png"]
    assert all(cv2.imread(str(path)).std() > 1 for path in paths)
