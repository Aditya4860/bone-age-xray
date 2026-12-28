import argparse
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUNDLE_NAME = "bundle.py"
ENTRY_NAME = "main.py"
TRAIN_KERNEL = "train"
BUNDLED_PATTERNS = ("boneage/*.py", "configs/*.yaml", "splits/*.csv", "results/target_stats.json")
BUNDLED_FOLDERS = ("boneage", "configs", "kaggle", "splits", "results/target_stats.json")

TEMPLATE = """import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

COMMIT = {commit}
RUN_CONFIGS = {run_configs}
FILES = json.loads({files})

root = Path(tempfile.mkdtemp(prefix="boneage_"))
for name, text in FILES.items():
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
os.environ["BONEAGE_COMMIT"] = COMMIT
os.environ["BONEAGE_RUN_CONFIGS"] = json.dumps(RUN_CONFIGS)
sys.path.insert(0, str(root))
runpy.run_path(str(root / "{entry}"), run_name="__main__")
"""


def git_output(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def current_commit() -> str:
    """The short commit hash, marked `-dirty` when bundled files have uncommitted changes."""
    commit = git_output("rev-parse", "--short", "HEAD")
    changed = git_output("status", "--porcelain", "--", *BUNDLED_FOLDERS)
    return f"{commit}-dirty" if changed else commit


def build_bundle(kernel_dir: Path, commit: str, run_configs: Sequence[str] = ()) -> str:
    """Return one script that recreates the package and configs, then runs the kernel's `main.py`."""
    paths = sorted(path for pattern in BUNDLED_PATTERNS for path in REPO.glob(pattern))
    files = {path.relative_to(REPO).as_posix(): path.read_text(encoding="utf-8") for path in paths}
    unknown = [name for name in run_configs if name not in files]
    if unknown:
        raise FileNotFoundError(f"{', '.join(unknown)}: not one of the bundled configs")
    files[ENTRY_NAME] = (kernel_dir / ENTRY_NAME).read_text(encoding="utf-8")
    return TEMPLATE.format(
        commit=repr(commit), run_configs=repr(list(run_configs)), files=repr(json.dumps(files)), entry=ENTRY_NAME
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bundle the package into the one script a Kaggle push uploads.")
    parser.add_argument("kernel_dir", type=Path)
    parser.add_argument(
        "--config", type=Path, nargs="+", default=[], help="the runs to train in order, for example configs/run1.yaml"
    )
    arguments = parser.parse_args()
    kernel_dir = arguments.kernel_dir
    if (kernel_dir.name == TRAIN_KERNEL) != bool(arguments.config):
        parser.error("--config is required for the train kernel and not used by the others")
    run_configs = [config.as_posix() for config in arguments.config]
    commit = current_commit()
    target = kernel_dir / BUNDLE_NAME
    target.write_text(build_bundle(kernel_dir, commit, run_configs), encoding="utf-8", newline="\n")
    print(", ".join([f"{target}: {target.stat().st_size / 1000:.0f} kB", f"commit {commit}", *run_configs]))


if __name__ == "__main__":
    main()
