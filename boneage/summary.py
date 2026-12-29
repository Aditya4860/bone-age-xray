import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from boneage.config import FinalConfig, MachineConfig, load_final_config, load_machine_config
from boneage.data import VAL_FOLD, read_grayscale, select_fold
from boneage.ensemble import average_months
from boneage.evaluate import (
    AVERAGES_NAME,
    DEFAULT_FINAL,
    MEMBER_PREDICTIONS_NAME,
    SCORED_NAME,
    compare_averages,
    compare_runs,
    signed_errors,
    write_json,
)
from boneage.preprocess import cached_folder
from boneage.train import DEFAULT_MACHINE, IMAGE_SOURCE, PREDICTIONS_NAME, load_labels_and_split

SUMMARY_PATH = Path("results/summary.json")
REFERENCE_RUN = "run3_convnext_tiny"
COMPARED_RUNS = ("run2", "run3_efficientnet_b3", "run4", "ablation_size256", "ablation_nosex", "ablation_clahe")
CONTRAST_RUN = "ablation_clahe"
CONTRAST_SIZE = 384
FAINT_SHARE = 0.25
CLOSE_MONTHS = 12
DECIMALS = 3
THREADS = 6
FIRST_VIEW = "_view0"


def rounded(values: dict[str, object]) -> dict[str, object]:
    return {name: round(value, DECIMALS) if isinstance(value, float) else value for name, value in values.items()}


def describe_difference(first: pd.DataFrame, second: pd.DataFrame) -> dict[str, object]:
    result = compare_runs(first, second)
    return {"images": len(first)} | rounded({name: float(value) for name, value in asdict(result).items()})


def faintest(ids: pd.Series, folder: Path, share: float) -> pd.Series:
    """Return the ids of the `share` of images with the lowest contrast, the standard deviation of their pixels."""
    with ThreadPoolExecutor(THREADS) as pool:
        contrast = np.array(list(pool.map(lambda image_id: read_grayscale(folder / f"{image_id}.png").std(), ids)))
    return ids[contrast <= np.quantile(contrast, share)]


def summarise_runs(machine: MachineConfig) -> dict[str, object]:
    """Compare each run with the reference run on the internal fold. A negative difference means a smaller error."""
    runs = {run: pd.read_csv(machine.output_dir / run / PREDICTIONS_NAME) for run in (REFERENCE_RUN, *COMPARED_RUNS)}
    folder = cached_folder(IMAGE_SOURCE, CONTRAST_SIZE, machine.cache_dir, machine.archive_root)
    faint = faintest(runs[REFERENCE_RUN]["id"], folder, FAINT_SHARE)
    pair = [runs[name][runs[name]["id"].isin(faint)] for name in (CONTRAST_RUN, REFERENCE_RUN)]
    return {
        "reference": REFERENCE_RUN,
        "minus_reference": {run: describe_difference(runs[run], runs[REFERENCE_RUN]) for run in COMPARED_RUNS},
        f"{CONTRAST_RUN}_on_faintest_quarter": describe_difference(*pair),
    }


def summarise_averages(config: FinalConfig, machine: MachineConfig) -> dict[str, dict[str, object]]:
    """Repeat the comparison of `evaluate --averages`, and compare averaging everything with the final model."""
    table = pd.read_csv(machine.output_dir / AVERAGES_NAME / MEMBER_PREDICTIONS_NAME)
    members = tuple(name.removesuffix(FIRST_VIEW) for name in table.columns if name.endswith(FIRST_VIEW))
    labels = select_fold(*load_labels_and_split(machine), VAL_FOLD).set_index("id")
    months = labels.loc[table["id"], "boneage"].to_numpy()
    rows = compare_averages(table, pd.Series(months), replace(config, members=members))
    truth = pd.DataFrame({"id": table["id"], "boneage": months})
    everything, final = (
        truth.assign(predicted=average_months(table, chosen, len(config.views))) for chosen in (members, config.members)
    )
    versions = {name: rounded(row[row != ""].dropna().to_dict()) for name, row in rows.iterrows()}
    return versions | {"all members with copies minus the final model": describe_difference(everything, final)}


def summarise_spread(scored: pd.DataFrame) -> dict[str, object]:
    errors = signed_errors(scored).abs()
    return {"images": len(scored)} | rounded(
        {
            f"share_within_{CLOSE_MONTHS}_months": float((errors <= CLOSE_MONTHS).mean()),
            "median_error": float(errors.median()),
            "largest_error": float(errors.max()),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Work out the comparisons in the write-up from saved predictions.")
    parser.add_argument("--final-config", type=Path, default=DEFAULT_FINAL)
    parser.add_argument("--machine", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--output", type=Path, default=SUMMARY_PATH)
    arguments = parser.parse_args()
    config, machine = load_final_config(arguments.final_config), load_machine_config(arguments.machine)
    summary = {
        "runs": summarise_runs(machine),
        "averages": summarise_averages(config, machine),
        "final_errors": summarise_spread(pd.read_csv(config.output_dir / SCORED_NAME)),
    }
    write_json(summary, arguments.output)
    print(arguments.output.read_text(encoding="utf-8"), end="")
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
