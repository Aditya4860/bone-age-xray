import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).parents[1]
LAYOUTS = {"with_owner": "input/datasets", "short": "input"}
IMAGES_PER_FOLDER = 3


@pytest.fixture(scope="module")
def pack() -> ModuleType:
    spec = importlib.util.spec_from_file_location("pack", REPO / "kaggle" / "pack.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_kaggle(root: Path, layout: str) -> Path:
    """Build a small copy of Kaggle's folders and a config that differs from the real one only in paths and counts."""
    owners = ("kmader/", "adityajain1503/") if layout == "with_owner" else ("", "")
    inputs = root / LAYOUTS[layout]
    train = inputs / f"{owners[0]}rsna-bone-age"
    val = inputs / f"{owners[1]}rsna-bone-age-validation"
    folders = [
        train / "boneage-training-dataset" / "boneage-training-dataset",
        train / "boneage-test-dataset" / "boneage-test-dataset",
        val / "boneage-validation-dataset-1",
        val / "boneage-validation-dataset-2",
    ]
    rng = np.random.default_rng(42)
    for number, folder in enumerate(folders):
        folder.mkdir(parents=True)
        for offset in range(IMAGES_PER_FOLDER):
            pixels = rng.integers(0, 256, (700, 560), dtype=np.uint8)
            cv2.imwrite(str(folder / f"{number * 100 + offset}.png"), pixels)
    text = (REPO / "configs" / "prep_kaggle.yaml").read_text(encoding="utf-8")
    values = yaml.safe_load(text.replace("/kaggle", root.as_posix()).replace("/tmp", (root / "tmp").as_posix()))
    values["sources"][0]["expected_count"] = IMAGES_PER_FOLDER
    values["sources"][1]["expected_count"] = 2 * IMAGES_PER_FOLDER
    config = root / "config.yaml"
    config.write_text(yaml.safe_dump(values), encoding="utf-8")
    return config


def test_prep_bundle_runs_on_its_own_with_both_kaggle_layouts(pack: ModuleType, tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.py"
    bundle.write_text(pack.build_bundle(REPO / "kaggle" / "prep", "abc1234"), encoding="utf-8")
    runs = {}
    for layout in LAYOUTS:
        config = fake_kaggle(tmp_path / layout, layout)
        command = [sys.executable, "-I", str(bundle), "--config", str(config)]
        runs[layout] = subprocess.Popen(
            command, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
    for layout, process in runs.items():
        output, _ = process.communicate(timeout=120)
        assert process.returncode == 0, output
        assert "commit abc1234" in output
        working = tmp_path / layout / "working"
        assert {path.name for path in working.iterdir()} == {
            "rsna_train_384.tar",
            "rsna_train_512.tar",
            "rsna_val_384.tar",
            "rsna_val_512.tar",
            "manifest.csv",
            "contact_sheet.png",
        }
        manifest = pd.read_csv(working / "manifest.csv")
        assert manifest.groupby(["source", "size"]).size().to_dict() == {
            ("rsna_train", 384): 3,
            ("rsna_train", 512): 3,
            ("rsna_val", 384): 6,
            ("rsna_val", 512): 6,
        }


@pytest.mark.parametrize("kernel", ["prep", "train"])
def test_kernels_are_private_and_named_consistently(kernel: str) -> None:
    metadata = json.loads((REPO / "kaggle" / kernel / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["is_private"] is True
    assert metadata["id"].split("/")[1] == metadata["title"] == f"boneage-{kernel}"
    assert metadata["enable_gpu"] is (kernel == "train")


def test_training_uses_the_prep_output() -> None:
    metadata = json.loads((REPO / "kaggle" / "train" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["kernel_sources"] == ["adityajain1503/boneage-prep"]
    assert not [name for name in metadata["dataset_sources"] if "validation" in name]
