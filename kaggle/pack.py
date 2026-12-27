import argparse
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUNDLE_NAME = "bundle.py"
ENTRY_NAME = "main.py"
BUNDLED_PATTERNS = ("boneage/*.py", "configs/*.yaml")

TEMPLATE = """import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

COMMIT = {commit}
FILES = json.loads({files})

root = Path(tempfile.mkdtemp(prefix="boneage_"))
for name, text in FILES.items():
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
os.environ["BONEAGE_COMMIT"] = COMMIT
sys.path.insert(0, str(root))
runpy.run_path(str(root / "{entry}"), run_name="__main__")
"""


def git_output(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def current_commit() -> str:
    """The short commit hash, marked `-dirty` when bundled files have uncommitted changes."""
    commit = git_output("rev-parse", "--short", "HEAD")
    changed = git_output("status", "--porcelain", "--", "boneage", "configs", "kaggle")
    return f"{commit}-dirty" if changed else commit


def build_bundle(kernel_dir: Path, commit: str) -> str:
    """Return one script that recreates the package and configs, then runs the kernel's `main.py`."""
    paths = sorted(path for pattern in BUNDLED_PATTERNS for path in REPO.glob(pattern))
    files = {path.relative_to(REPO).as_posix(): path.read_text(encoding="utf-8") for path in paths}
    files[ENTRY_NAME] = (kernel_dir / ENTRY_NAME).read_text(encoding="utf-8")
    return TEMPLATE.format(commit=repr(commit), files=repr(json.dumps(files)), entry=ENTRY_NAME)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bundle the package into the one script a Kaggle push uploads.")
    parser.add_argument("kernel_dir", type=Path)
    kernel_dir = parser.parse_args().kernel_dir
    commit = current_commit()
    target = kernel_dir / BUNDLE_NAME
    target.write_text(build_bundle(kernel_dir, commit), encoding="utf-8", newline="\n")
    print(f"{target}: {target.stat().st_size / 1000:.0f} kB, commit {commit}")


if __name__ == "__main__":
    main()
