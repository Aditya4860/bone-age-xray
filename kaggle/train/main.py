import argparse
import json
import os
import platform
import traceback
from pathlib import Path

import albumentations
import cv2
import timm
import torch

from boneage.config import MachineConfig, RunConfig, load_machine_config, load_run_config
from boneage.train import train

DEFAULT_MACHINE = Path("configs/machine_kaggle.yaml")


def train_each(runs: list[RunConfig], machine: MachineConfig, device: torch.device) -> list[str]:
    """Train the runs in order and return the names of those that failed. A failed run does not stop the later ones."""
    failed = []
    for run in runs:
        try:
            record = train(run, machine, device)
            print(f"{record.run}: best val MAE {record.best_mae} months, {record.gpu_minutes} GPU minutes", flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(run.name)
    return failed


def main() -> None:
    """Train every chosen run. The job itself fails only when no run succeeds, so finished runs are always saved."""
    os.chdir(Path(__file__).parent)
    parser = argparse.ArgumentParser()
    bundled = [Path(name) for name in json.loads(os.environ["BONEAGE_RUN_CONFIGS"])]
    parser.add_argument("--config", type=Path, nargs="+", default=bundled)
    parser.add_argument("--machine", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_known_args()[0]
    names = ", ".join(str(config) for config in arguments.config)
    print(f"commit {os.environ['BONEAGE_COMMIT']}, runs {names}, python {platform.python_version()}")
    print(f"torch {torch.__version__}, timm {timm.__version__}, opencv {cv2.__version__}", end=", ")
    print(f"albumentations {albumentations.__version__}", flush=True)
    if arguments.device == "cuda":
        print(f"{torch.cuda.get_device_name(0)}, {os.cpu_count()} CPU cores", flush=True)
    runs = [load_run_config(config) for config in arguments.config]
    failed = train_each(runs, load_machine_config(arguments.machine), torch.device(arguments.device))
    print(
        f"{len(runs) - len(failed)} of {len(runs)} runs finished" + (f", FAILED: {', '.join(failed)}" if failed else "")
    )
    if len(failed) == len(runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
