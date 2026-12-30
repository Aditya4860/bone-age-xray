import os
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import spaces
import torch
from huggingface_hub import snapshot_download

from app.app import Hosting, build_page, launch_options, load_final_score, upload_folder
from boneage.config import load_final_config, load_machine_config
from boneage.evaluate import DEFAULT_FINAL
from boneage.predict import BoneAgePredictor, Estimate, read_xray
from boneage.train import DEFAULT_MACHINE

MODEL_REPO = "MODEL_REPO"
GPU_SECONDS = 15
MAX_UPLOAD = "20mb"
EXAMPLE = Path(__file__).with_name("example_xray.jpg")
EXAMPLE_SEX = "Boy"
ONLINE = Hosting(
    keep_copies_seconds=600,
    closing_lines=(
        "- This page deletes its copies of uploads after about 20 minutes.\n"
        "- The [project page](https://github.com/Aditya4860/bone-age-xray) shows how the model was built and tested, "
        "and where the example X-ray comes from."
    ),
    upload_warning=(
        "**Uploads leave your computer.** They go to Hugging Face, which runs this page. "
        "Don't upload a patient's X-ray, or a picture with a name or other personal details on it."
    ),
    example=(str(EXAMPLE), EXAMPLE_SEX) if EXAMPLE.is_file() else None,
)


def find_checkpoints(model_repo: str | None) -> Path:
    """Download the trained model from Hugging Face, or use the one on this computer when no repository is named."""
    if model_repo:
        return Path(snapshot_download(model_repo, allow_patterns="*/best.pt"))
    return load_machine_config(DEFAULT_MACHINE).checkpoint_dir


def checked(estimate: Callable[[Path, bool], Estimate]) -> Callable[[Path, bool], Estimate]:
    """Read the file before asking for a GPU, so a broken one costs no GPU time and gets the clear message."""

    def check_and_estimate(path: Path, male: bool) -> Estimate:
        read_xray(path)
        return estimate(path, male)

    return check_and_estimate


def main() -> None:
    """Run the page as on Hugging Face. Its GPU is only lent to `estimate_on_gpu`, which runs in its own process."""
    cv2.setNumThreads(1)
    config = load_final_config(DEFAULT_FINAL)
    checkpoints = find_checkpoints(os.environ.get(MODEL_REPO))
    machine = replace(load_machine_config(DEFAULT_MACHINE), checkpoint_dir=checkpoints)
    predictor = BoneAgePredictor(config, machine, torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    @spaces.GPU(duration=GPU_SECONDS)
    def estimate_on_gpu(path: Path, male: bool) -> Estimate:
        return predictor.estimate(path, male)

    with upload_folder(Path(tempfile.gettempdir()) / "boneage_demo_online"):
        build_page(checked(estimate_on_gpu), load_final_score(config.metrics_json), ONLINE).launch(
            max_file_size=MAX_UPLOAD, ssr_mode=False, **launch_options()
        )


if __name__ == "__main__":
    main()
