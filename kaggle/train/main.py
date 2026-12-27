import argparse
import os
import platform
from pathlib import Path

import albumentations
import cv2
import timm
import torch

from boneage.config import load_machine_config, load_run_config
from boneage.train import train

DEFAULT_MACHINE = Path("configs/machine_kaggle.yaml")


def main() -> None:
    os.chdir(Path(__file__).parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(os.environ["BONEAGE_RUN_CONFIG"]))
    parser.add_argument("--machine", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_known_args()[0]
    print(f"commit {os.environ['BONEAGE_COMMIT']}, config {arguments.config}, python {platform.python_version()}")
    print(f"torch {torch.__version__}, timm {timm.__version__}, opencv {cv2.__version__}", end=", ")
    print(f"albumentations {albumentations.__version__}", flush=True)
    if arguments.device == "cuda":
        print(f"{torch.cuda.get_device_name(0)}, {os.cpu_count()} CPU cores", flush=True)
    record = train(
        load_run_config(arguments.config), load_machine_config(arguments.machine), torch.device(arguments.device)
    )
    print(f"{record.run}: best val MAE {record.best_mae} months, {record.gpu_minutes} GPU minutes")


if __name__ == "__main__":
    main()
