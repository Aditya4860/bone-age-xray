import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/Aditya4860/bone-age-xray"
PYTHON = "3.12.12"
SPACE_FOLDER = Path("outputs/hosting/space")
MODEL_FOLDER = Path("outputs/hosting/model")
EXAMPLE_SOURCE = Path("data/demo/example_xray.jpg")
EXAMPLE_TARGET = Path("app/example_xray.jpg")
START, SPACE_README = Path("hosting/start.py"), Path("hosting/space_readme.md")
SHIPPED = (
    "boneage",
    "app",
    "configs/final.yaml",
    "configs/machine_local.yaml",
    "results/final_metrics.json",
    "LICENSE",
)
NOT_NEEDED_ONLINE = ("gradio", "spaces", "kaggle", "pytest", "ruff", "ipykernel", "nbconvert")
MODEL_CARD_HEADER = """---
license: other
license_name: rsna-2017-challenge-terms
license_link: https://www.rsna.org/rsnai/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017
tags: [bone-age, x-ray, medical-imaging, not-for-clinical-use]
---

"""


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def shipped_files() -> list[Path]:
    """List what goes online. Only files that are committed unchanged are allowed, so nothing private slips in."""
    paths = (*SHIPPED, START.as_posix(), SPACE_README.as_posix(), "requirements.txt", "MODEL_CARD.md")
    if git("status", "--porcelain", "--", *paths):
        raise RuntimeError("Commit all changes first, so the page belongs to a known version of the code")
    return [Path(name) for name in git("ls-files", "--", *SHIPPED).splitlines()]


def pinned(requirements: str) -> dict[str, str]:
    return dict(line.split("==") for line in requirements.split())


def online_requirements(requirements: str) -> str:
    """Leave out the tools that the page does not use, and what Hugging Face installs by itself."""
    kept = {name: version for name, version in pinned(requirements).items() if name not in NOT_NEEDED_ONLINE}
    return "".join(f"{name}=={version}\n" for name, version in kept.items())


def absolute_links(text: str) -> str:
    """Point links to files of this project at GitHub, because the model page does not hold those files."""
    text = re.sub(r"!\[([^\]]*)\]\((?!http)([^)]+)\)", rf"![\1]({GITHUB}/raw/main/\2)", text)
    return re.sub(r"(?<!!)\[([^\]]*)\]\((?!http)([^)]+)\)", rf"[\1]({GITHUB}/blob/main/\2)", text)


def empty_folder(path: Path) -> Path:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path


def build_space(folder: Path) -> None:
    files = shipped_files()
    empty_folder(folder)
    for path in files:
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / path, folder / path)
    shutil.copy(REPO / EXAMPLE_SOURCE, folder / EXAMPLE_TARGET)
    shutil.copy(REPO / START, folder / START.name)
    requirements = (REPO / "requirements.txt").read_text(encoding="utf-8")
    (folder / "requirements.txt").write_text(online_requirements(requirements), encoding="utf-8", newline="\n")
    metrics = json.loads((REPO / "results/final_metrics.json").read_text(encoding="utf-8"))
    readme = (
        (REPO / SPACE_README)
        .read_text(encoding="utf-8")
        .format(
            gradio=pinned(requirements)["gradio"],
            python=PYTHON,
            error=metrics["final_model"]["mae"],
            commit=git("rev-parse", "--short", "HEAD"),
        )
    )
    (folder / "README.md").write_text(readme, encoding="utf-8", newline="\n")


def build_model(folder: Path, checkpoints: Path) -> None:
    """Collect the final model's files. They must be the very files that were scored on the official test set."""
    metrics = json.loads((REPO / "results/final_metrics.json").read_text(encoding="utf-8"))
    empty_folder(folder)
    for member, expected in metrics["predictions"]["model"]["members"].items():
        source = checkpoints / member / "best.pt"
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{source} is not the model that was scored")
        (folder / member).mkdir()
        shutil.copy(source, folder / member / source.name)
    card = MODEL_CARD_HEADER + absolute_links((REPO / "MODEL_CARD.md").read_text(encoding="utf-8"))
    (folder / "README.md").write_text(card, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the two folders for Hugging Face. Nothing is uploaded.")
    parser.add_argument("--space", type=Path, default=REPO / SPACE_FOLDER)
    parser.add_argument("--model", type=Path, default=REPO / MODEL_FOLDER)
    arguments = parser.parse_args()
    build_space(arguments.space)
    build_model(arguments.model, REPO / "checkpoints")
    for folder in (arguments.space, arguments.model):
        files = [path for path in folder.rglob("*") if path.is_file()]
        print(f"{folder}: {len(files)} files, {sum(path.stat().st_size for path in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
