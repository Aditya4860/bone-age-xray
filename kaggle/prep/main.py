import argparse
import os
import platform
from pathlib import Path

import cv2

from boneage.config import load_prep_config
from boneage.preprocess import run

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "prep_kaggle.yaml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    config = load_prep_config(parser.parse_known_args()[0].config)
    print(f"commit {os.environ['BONEAGE_COMMIT']}, python {platform.python_version()}, opencv {cv2.__version__}")
    print(f"{os.cpu_count()} CPU cores, sources {[source.name for source in config.sources]}", flush=True)
    run(config)


if __name__ == "__main__":
    main()
