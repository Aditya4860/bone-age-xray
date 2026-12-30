import json
import re
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).parents[1]
README, MODEL_CARD = "README.md", "MODEL_CARD.md"
PAGES = (README, MODEL_CARD, "docs/data.md", "docs/reproduce.md", "docs/hosting.md")
GROUP_NAMES = {"all": "All", "girls": "Girls", "boys": "Boys", "15+ years": "15 years and over"}
RUN_ROWS = {
    "run0": "Baseline: always guess the average age for the child's sex",
    "run2": "ResNet-50 on 384-pixel images",
    "run3_efficientnet_b3": "EfficientNet-B3 on 384-pixel images",
    "run3_convnext_tiny": "ConvNeXt-Tiny on 384-pixel images",
    "run4": "ConvNeXt-Tiny on 512-pixel images",
    "ablation_size256": "ConvNeXt-Tiny on 256-pixel images",
    "ablation_nosex": "ConvNeXt-Tiny on 384-pixel images, without the child's sex",
    "ablation_clahe": "ConvNeXt-Tiny on 384-pixel images, with boosted contrast",
}


def read_page(name: str) -> str:
    """Return the page as one line without bold marks, so line breaks and emphasis don't matter."""
    return " ".join((REPO / name).read_text(encoding="utf-8").replace("**", "").split())


def read_results(name: str) -> dict:
    return json.loads((REPO / "results" / name).read_text(encoding="utf-8"))


def assert_stated(page: str, *phrases: str) -> None:
    text = read_page(page)
    assert not [phrase for phrase in phrases if phrase not in text]


def lean(bias: float) -> str:
    return f"{abs(bias):.1f} too {'old' if bias > 0 else 'young'}"


def test_the_final_table_matches_the_result_file() -> None:
    metrics = read_results("final_metrics.json")
    for group, result in metrics["final_model"]["groups"].items():
        row = f"| {GROUP_NAMES.get(group, group)} | {result['images']:,} | {result['mae']:.2f} months |"
        row += f" {lean(result['bias'])} |"
        assert_stated(README, row)
        assert_stated(MODEL_CARD, f"{row} {metrics['baseline']['groups'][group]['mae']:.2f} months |")


def test_the_headline_matches_the_result_file() -> None:
    metrics, spread = read_results("final_metrics.json"), read_results("summary.json")["final_errors"]
    model, share = metrics["final_model"], f"{100 * spread['share_within_12_months']:.0f}% of the"
    limits, largest = f"{model['low']:.2f} to {model['high']:.2f}", f"{spread['largest_error']:.0f} months"
    assert_stated(README, f"{model['mae']:.2f} months away", f"gives {metrics['baseline']['mae']:.2f} months")
    for page in (README, MODEL_CARD):
        assert_stated(page, limits, share, f"error is {largest}", f"{metrics['images']:,} X-rays")


def test_the_model_comparison_matches_the_run_table() -> None:
    errors = pd.read_csv(REPO / "results" / "runs.csv").set_index("run")["best_mae"]
    assert_stated(README, *(f"| {method} | {errors[run]:.1f} months |" for run, method in RUN_ROWS.items()))
    assert_stated("docs/reproduce.md", f"| Baseline, {errors['run0']:.1f} months |")
    seeds = [f"{errors[run]:.2f}" for run in ("run4", "run5_seed43", "run5_seed44")]
    for page in (README, "docs/reproduce.md"):
        assert_stated(page, f"gave {seeds[0]}, {seeds[1]} and {seeds[2]} months")


def test_the_image_counts_match_the_split() -> None:
    folds = pd.read_csv(REPO / "splits" / "train_val_split.csv")["fold"].value_counts()
    training, tuning = f"{folds['train']:,}", f"{folds['val']:,}"
    official = f"{read_results('final_metrics.json')['images']:,}"
    assert_stated(
        README,
        f"trains one on {training} X-rays, and tests it once on {official} X-rays",
        f"These errors are on {tuning} other X-rays",
        f"{folds.sum():,} labelled X-rays are split into {training} for training and {tuning} for comparing",
        f"validation set of {official} X-rays was scored once",
    )
    assert_stated(MODEL_CARD, f"{training} X-rays from the RSNA", f"and {tuning} more for choosing between models")


def test_the_uneven_errors_match_the_result_file() -> None:
    groups = read_results("final_metrics.json")["final_model"]["groups"]
    share = read_results("summary.json")["final_errors"]["share_within_12_months"]
    youngest, oldest = groups["0-5 years"]["bias"], groups["15+ years"]["bias"]
    assert_stated(README, f"Under 5 years, the model says {youngest:.1f} months too much on average")
    assert_stated(
        MODEL_CARD,
        f"under 5 are estimated {youngest:.1f} months too old on average",
        f"15 and over {-oldest:.1f} months too young",
        f"{groups['girls']['mae']:.2f} against {groups['boys']['mae']:.2f} months",
        f"About 1 in {1 / (1 - share):.0f} estimates is more than a year off",
    )


def test_the_comparisons_match_the_summary() -> None:
    summary = read_results("summary.json")
    runs, averages = summary["runs"]["minus_reference"], summary["averages"]
    larger, without_sex = runs["run4"], runs["ablation_nosex"]
    assert_stated(
        README,
        f"by {-larger['difference']:.2f} months (95% range {-larger['high']:.2f} to {-larger['low']:.2f})",
        f"adds {without_sex['difference']:.2f} months of error"
        f" (95% range {without_sex['low']:.2f} to {without_sex['high']:.2f})",
        f"gives {averages['run4 with copies']['mae']:.2f} months",
        f"gives {averages['all members with copies']['mae']:.2f}, too close to"
        f" {averages['run4 with copies']['mae']:.2f}",
    )
    ties = [
        runs["ablation_clahe"],
        summary["runs"]["ablation_clahe_on_faintest_quarter"],
        averages["all members with copies minus the final model"],
    ]
    assert all(tie["low"] < 0 < tie["high"] for tie in ties)


def test_the_weaknesses_match_the_result_files() -> None:
    markers, heat = read_results("marker_summary.json"), read_results("gradcam_summary.json")["random"]
    letters, film = markers["prediction_moves_without_markers"], markers["prediction_moves_without_empty_film"]
    for page in (README, MODEL_CARD):
        assert_stated(page, f"by {letters['mean']:.1f} months on average and by up to {letters['largest']:.1f}")
    assert_stated(
        README,
        f"moves it by {film['mean']:.2f} on average",
        f"In {heat['images']} random X-rays, {100 * heat['strong_heat_outside']:.0f}% of the strong heat",
    )


@pytest.mark.parametrize("page", PAGES)
def test_links_to_files_in_the_repository_work(page: str) -> None:
    text = (REPO / page).read_text(encoding="utf-8")
    links = [link for link in re.findall(r"\]\(([^)#\s]+)\)", text) if not link.startswith("http")]
    assert not [link for link in links if not ((REPO / page).parent / link).exists()]


@pytest.mark.parametrize("page", [README, MODEL_CARD])
def test_both_pages_say_it_is_not_a_medical_device(page: str) -> None:
    assert_stated(page, "learning project, not a medical device")


def test_the_guide_lists_every_training_run_and_its_time() -> None:
    runs = pd.read_csv(REPO / "results" / "runs.csv").set_index("run")["gpu_minutes"].drop(["run0", "run1"])
    guide = read_page("docs/reproduce.md")
    for run, minutes in runs.items():
        assert f"--config configs/{run}.yaml` | {minutes:.0f}" in guide
        assert (REPO / "configs" / f"{run}.yaml").is_file()
