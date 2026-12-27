import argparse
import json
import os
import subprocess
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import pandas as pd

DEFAULT_RUNS_CSV = Path("results/runs.csv")
COMMIT_VARIABLE = "BONEAGE_COMMIT"


@dataclass(frozen=True)
class RunRecord:
    run: str
    backbone: str
    size: int | None
    epochs: int
    best_mae: float
    gpu_minutes: float
    commit: str
    gpu: str = ""

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> "RunRecord":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def current_commit() -> str:
    """The bundled commit on Kaggle, otherwise the local one, marked `-dirty` when tracked files have changed."""
    if COMMIT_VARIABLE in os.environ:
        return os.environ[COMMIT_VARIABLE]
    command = ["git", "describe", "--always", "--dirty", "--exclude", "*"]
    return subprocess.run(command, cwd=Path(__file__).parent, check=True, capture_output=True, text=True).stdout.strip()


def record_run(record: RunRecord, runs_csv: Path) -> None:
    """Add the run as a new row, or replace the row it already has."""
    columns = [field.name for field in fields(RunRecord)]
    row = {name: "" if value is None else str(value) for name, value in asdict(record).items()}
    if runs_csv.exists():
        table = pd.read_csv(runs_csv, dtype=str, keep_default_na=False)
    else:
        table = pd.DataFrame(columns=columns, dtype=str)
    rows = table.to_dict("records")
    position = next((index for index, existing in enumerate(rows) if existing["run"] == record.run), len(rows))
    rows[position : position + 1] = [row]
    runs_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(runs_csv, index=False, lineterminator="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Add a finished run to the results table.")
    parser.add_argument("summary", type=Path, help="the run's summary.json")
    parser.add_argument("--runs-csv", type=Path, default=DEFAULT_RUNS_CSV)
    arguments = parser.parse_args()
    record = RunRecord.load(arguments.summary)
    record_run(record, arguments.runs_csv)
    print(f"{arguments.runs_csv}: {record.run}, MAE {record.best_mae} months")


if __name__ == "__main__":
    main()
