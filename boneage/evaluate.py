import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boneage.baseline import mean_age_by_sex, predict_mean_age
from boneage.config import FinalConfig, MachineConfig, load_final_config, load_machine_config
from boneage.data import TRAIN_FOLD, VAL_FOLD, select_fold
from boneage.ensemble import average_months, column_name, member_checkpoint, predict_members
from boneage.runlog import current_commit
from boneage.train import (
    DEFAULT_MACHINE,
    IMAGE_SOURCE,
    build_loaders,
    load_checkpoint,
    load_labels_and_split,
    predict_months,
    predictions_table,
)

AGE_BANDS = {"0-5 years": (0, 60), "5-10 years": (60, 120), "10-15 years": (120, 180), "15+ years": (180, math.inf)}
NORMAL_95 = 1.96
DECIMALS = 3
DEFAULT_FINAL = Path("configs/final.yaml")
AVERAGES_NAME = "averages"
OFFICIAL_SOURCE = "rsna_val"
ID_COLUMN, SEX_COLUMN, AGE_COLUMN = "Image ID", "male", "Bone Age (months)"
MEMBER_PREDICTIONS_NAME = "member_predictions.csv"
SCORED_NAME = "scored_predictions.csv"
RECORD_NAME = "record.json"


@dataclass(frozen=True)
class PairedDifference:
    """How much larger the first run's error is, in months, with the 95% range of that difference."""

    difference: float
    low: float
    high: float

    @property
    def is_tie(self) -> bool:
        return self.low <= 0 <= self.high


def signed_errors(predictions: pd.DataFrame) -> pd.Series:
    return predictions["predicted"] - predictions["boneage"]


def error_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Images, MAE and bias (positive = predicted too old) for everyone, each sex and each age band, in months."""
    male, months = predictions["male"], predictions["boneage"]
    groups = {"all": male.notna(), "girls": ~male, "boys": male}
    groups |= {name: (months >= low) & (months < high) for name, (low, high) in AGE_BANDS.items()}
    errors = signed_errors(predictions)
    rows = [
        {"group": name, "images": int(chosen.sum()), "mae": errors[chosen].abs().mean(), "bias": errors[chosen].mean()}
        for name, chosen in groups.items()
    ]
    return pd.DataFrame(rows).set_index("group")


def worst_cases(predictions: pd.DataFrame, count: int) -> pd.DataFrame:
    order = signed_errors(predictions).abs().sort_values(ascending=False, kind="stable").index
    return predictions.loc[order[:count]].reset_index(drop=True)


def compare_runs(first: pd.DataFrame, second: pd.DataFrame) -> PairedDifference:
    """Compare two runs image by image. Both must have predicted the same images."""
    pairs = first.merge(second, on="id", validate="one_to_one", suffixes=("_first", "_second"))
    if not len(pairs) == len(first) == len(second):
        raise ValueError("The two runs did not predict the same images")
    gaps = (pairs["predicted_first"] - pairs["boneage_first"]).abs()
    gaps -= (pairs["predicted_second"] - pairs["boneage_second"]).abs()
    margin = NORMAL_95 * gaps.std(ddof=1) / math.sqrt(len(gaps))
    return PairedDifference(gaps.mean(), gaps.mean() - margin, gaps.mean() + margin)


def predict_internal_fold(checkpoint: Path, machine: MachineConfig, device: torch.device) -> pd.DataFrame:
    session, run, stats = load_checkpoint(checkpoint, device)
    _, val_loader = build_loaders(run, machine, stats, pin_memory=False)
    predicted: np.ndarray = predict_months(session, val_loader, stats)
    return predictions_table(val_loader.dataset, predicted)


def compare_averages(table: pd.DataFrame, months: pd.Series, config: FinalConfig) -> pd.DataFrame:
    """Score each way of averaging, and compare each extra with the simpler version it builds on."""
    first, everyone, copies = config.members[:1], config.members, len(config.views)
    versions = {f"{member} alone": ((member,), 1) for member in everyone}
    versions[f"{first[0]} with copies"] = (first, copies)
    versions["all members"] = (everyone, 1)
    versions["all members with copies"] = (everyone, copies)
    simpler = {
        f"{first[0]} with copies": f"{first[0]} alone",
        "all members": f"{first[0]} alone",
        "all members with copies": "all members",
    }
    truth = pd.DataFrame({"id": table["id"], "boneage": months.to_numpy()})
    scored = {name: truth.assign(predicted=average_months(table, *version)) for name, version in versions.items()}
    rows = []
    for name, predictions in scored.items():
        row = {"version": name, "mae": signed_errors(predictions).abs().mean(), "compared_with": simpler.get(name, "")}
        if name in simpler:
            row |= asdict(compare_runs(predictions, scored[simpler[name]]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("version")


def score_averages(config: FinalConfig, machine: MachineConfig, device: torch.device) -> pd.DataFrame:
    """Compare the ways of averaging on the internal validation fold."""
    labels = select_fold(*load_labels_and_split(machine), VAL_FOLD)
    table = predict_members(config, labels, IMAGE_SOURCE, machine, device)
    folder = machine.output_dir / AVERAGES_NAME
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / MEMBER_PREDICTIONS_NAME, index=False, lineterminator="\n")
    return compare_averages(table, labels["boneage"], config)


def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(values: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def require_ready(config: FinalConfig) -> None:
    if not config.frozen:
        raise RuntimeError("The final model is not chosen yet: `frozen` is false in the final config")
    if config.metrics_json.exists():
        scored_at = json.loads(config.metrics_json.read_text(encoding="utf-8"))["scored_at"]
        raise RuntimeError(f"The official set was already scored, at {scored_at}. It is scored only once")
    if current_commit().endswith("-dirty"):
        raise RuntimeError("Commit all changes first, so the score belongs to a known version of the code")


def describe_model(config: FinalConfig, machine: MachineConfig) -> dict[str, object]:
    checkpoints = {member: member_checkpoint(member, machine) for member in config.members}
    hashes = {member: hashlib.sha256(path.read_bytes()).hexdigest() for member, path in checkpoints.items()}
    return {"members": hashes, "views": [asdict(view) for view in config.views]}


def check_official_ids(config: FinalConfig, ids: pd.Series) -> None:
    if len(ids) != config.official_images or ids.duplicated().any():
        raise ValueError(
            f"Expected {config.official_images} different images, found {ids.nunique()} in {len(ids)} rows"
        )


def load_official_inputs(config: FinalConfig) -> pd.DataFrame:
    """Read the ids and sex of the official images. The bone ages in the same file are left out."""
    types = {ID_COLUMN: "int64", SEX_COLUMN: "bool"}
    table = pd.read_csv(config.official_csv, usecols=list(types), dtype=types)
    check_official_ids(config, table[ID_COLUMN])
    return table.rename(columns={ID_COLUMN: "id"})[["id", "male"]]


def load_official_ages(config: FinalConfig) -> pd.DataFrame:
    """Read the true bone ages of the official images. Only `score_official` may call this."""
    table = pd.read_csv(config.official_csv, usecols=[ID_COLUMN, AGE_COLUMN])
    check_official_ids(config, table[ID_COLUMN])
    if table[AGE_COLUMN].isna().any():
        raise ValueError("Some official images have no bone age")
    return table.rename(columns={ID_COLUMN: "id", AGE_COLUMN: "boneage"})[["id", "boneage"]]


def predict_official(
    config: FinalConfig, machine: MachineConfig, device: torch.device
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Predict the official images, or return the predictions saved earlier. Saved predictions are never replaced."""
    table_path, record_path = config.output_dir / MEMBER_PREDICTIONS_NAME, config.output_dir / RECORD_NAME
    model = describe_model(config, machine)
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["model"] != model:
            raise RuntimeError(f"{config.output_dir} holds official predictions of a different model")
    else:
        table = predict_members(config, load_official_inputs(config), OFFICIAL_SOURCE, machine, device)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(table_path, index=False, lineterminator="\n")
        record = {"predicted_at": timestamp(), "commit": current_commit(), "model": model}
        write_json(record, record_path)
    return pd.read_csv(table_path), record


def summarise_errors(predictions: pd.DataFrame) -> dict[str, object]:
    errors = signed_errors(predictions).abs()
    margin = NORMAL_95 * errors.std(ddof=1) / math.sqrt(len(errors))
    groups = error_table(predictions).round(DECIMALS).to_dict("index")
    limits = {"mae": errors.mean(), "low": errors.mean() - margin, "high": errors.mean() + margin}
    return {name: round(float(value), DECIMALS) for name, value in limits.items()} | {"groups": groups}


def score_official(config: FinalConfig, machine: MachineConfig, device: torch.device) -> dict[str, object]:
    """Score the final model on the official set, once. All predictions are saved before any bone age is read."""
    require_ready(config)
    table, record = predict_official(config, machine, device)
    if "ages_first_read_at" not in record:
        record["ages_first_read_at"] = timestamp()
        write_json(record, config.output_dir / RECORD_NAME)
    table = table.merge(load_official_ages(config), on="id", validate="one_to_one")
    check_official_ids(config, table["id"])

    predicted = average_months(table, config.members, len(config.views))
    age_by_sex = mean_age_by_sex(select_fold(*load_labels_and_split(machine), TRAIN_FOLD))
    scored = table[["id", "male", "boneage"]].assign(predicted=predicted, baseline=predict_mean_age(table, age_by_sex))
    scored.to_csv(config.output_dir / SCORED_NAME, index=False, lineterminator="\n")
    single = {member: (table[column_name(member, 0)] - table["boneage"]).abs().mean() for member in config.members}
    metrics = {
        "scored_at": timestamp(),
        "commit": current_commit(),
        "predictions": record,
        "images": len(scored),
        "final_model": summarise_errors(scored),
        "baseline": summarise_errors(scored.assign(predicted=scored["baseline"])),
        "single_models_mae": {member: round(float(mae), DECIMALS) for member, mae in single.items()},
    }
    write_json(metrics, config.metrics_json)
    return metrics


def print_official(metrics: dict[str, object]) -> None:
    for name in ("final_model", "baseline"):
        result = metrics[name]
        span = f"95% range {result['low']:.2f} to {result['high']:.2f}"
        print(f"{name}: {result['mae']:.2f} months on {metrics['images']} official images ({span})")
        print(pd.DataFrame.from_dict(result["groups"], orient="index").round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Score models. Only --final reads the official validation labels.")
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--checkpoint", type=Path, help="score one model on the internal validation fold")
    task.add_argument("--averages", action="store_true", help="compare ways of averaging on the internal fold")
    task.add_argument("--final", action="store_true", help="score the final model on the official set, once")
    parser.add_argument(
        "--members", nargs="+", help="with --averages, the runs to compare instead of the final model's"
    )
    parser.add_argument("--final-config", type=Path, default=DEFAULT_FINAL)
    parser.add_argument("--machine", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()
    if arguments.members and not arguments.averages:
        parser.error("--members only works with --averages")
    machine, device = load_machine_config(arguments.machine), torch.device(arguments.device)
    if arguments.checkpoint:
        print(error_table(predict_internal_fold(arguments.checkpoint, machine, device)).round(2).to_string())
    elif arguments.averages:
        config = load_final_config(arguments.final_config)
        config = replace(config, members=tuple(arguments.members or config.members))
        table = score_averages(config, machine, device)
        print(table.round(2).to_string(na_rep=""))
    else:
        print_official(score_official(load_final_config(arguments.final_config), machine, device))


if __name__ == "__main__":
    main()
