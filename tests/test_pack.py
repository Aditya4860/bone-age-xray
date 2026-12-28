import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import IMAGE_SIZE, Workspace, write_yaml

from boneage.config import MachineConfig, RunConfig
from boneage.preprocess import pack_folder
from boneage.runlog import RunRecord

REPO = Path(__file__).parents[1]
LAYOUTS = {"with_owner": "input/datasets", "short": "input"}
PREP_FOLDERS = {"with_owner": "input/notebooks/adityajain1503/boneage-prep", "short": "input/boneage-prep"}
IMAGES_PER_FOLDER = 3


def load_script(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pack() -> ModuleType:
    return load_script(REPO / "kaggle" / "pack.py")


@pytest.fixture(scope="module")
def train_job() -> ModuleType:
    return load_script(REPO / "kaggle" / "train" / "main.py")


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


def fake_training_kaggle(workspace: Workspace, layout: str) -> Path:
    """Turn a workspace into Kaggle's folders. Its `rsna_val` archive is broken, so opening it would fail."""
    root = workspace.root
    prep = root / PREP_FOLDERS[layout]
    images = Path(str(IMAGE_SIZE)) / "rsna_train"
    pack_folder(root / "cache", images, prep / f"rsna_train_{IMAGE_SIZE}.tar")
    (prep / f"rsna_val_{IMAGE_SIZE}.tar").write_bytes(b"not an archive")
    dataset = root / LAYOUTS[layout] / ("kmader/rsna-bone-age" if layout == "with_owner" else "rsna-bone-age")
    dataset.mkdir(parents=True)
    (root / "labels.csv").rename(dataset / "boneage-training-dataset.csv")
    text = (REPO / "configs" / "machine_kaggle.yaml").read_text(encoding="utf-8")
    values = yaml.safe_load(text.replace("/kaggle", root.as_posix()).replace("/tmp", (root / "tmp").as_posix()))
    values |= {"split_csv": str(root / "split.csv"), "target_stats_json": str(root / "stats.json"), "workers": 0}
    return write_yaml(root / "machine_kaggle.yaml", values)


def test_train_bundle_runs_twice_alike_and_never_opens_the_validation_images(
    pack: ModuleType, make_workspace: Callable[[str], Workspace], tmp_path: Path
) -> None:
    bundle = tmp_path / "bundle.py"
    text = pack.build_bundle(REPO / "kaggle" / "train", "abc1234", ["configs/run1.yaml"])
    bundle.write_text(text, encoding="utf-8")
    runs = {}
    for layout in LAYOUTS:
        workspace = make_workspace(layout)
        machine = fake_training_kaggle(workspace, layout)
        values = yaml.safe_load(workspace.run_yaml.read_text(encoding="utf-8"))
        again = write_yaml(workspace.root / "again.yaml", values | {"name": "again"})
        command = [sys.executable, "-I", str(bundle), "--device", "cpu"]
        command += ["--config", str(workspace.run_yaml), str(again), "--machine", str(machine)]
        runs[layout] = subprocess.Popen(
            command, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
    for layout, process in runs.items():
        output, _ = process.communicate(timeout=180)
        assert process.returncode == 0, output
        assert "2 of 2 runs finished" in output
        root = tmp_path / layout
        for name in ("smoke", "again"):
            assert {path.name for path in (root / "working/checkpoints" / name).iterdir()} == {"best.pt", "last.pt"}
            results = root / "working/outputs" / name
            assert {path.name for path in results.iterdir()} == {"history.csv", "summary.json", "val_predictions.csv"}
            summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
            assert (summary["run"], summary["commit"]) == (name, "abc1234")
        first, second = (root / "working/outputs" / name / "val_predictions.csv" for name in ("smoke", "again"))
        assert first.read_bytes() == second.read_bytes()
        assert [path.name for path in (root / "tmp/cache" / str(IMAGE_SIZE)).iterdir()] == ["rsna_train"]


@pytest.mark.parametrize("broken", [["first"], ["first", "second", "third"]])
def test_a_failed_run_does_not_stop_the_others(
    train_job: ModuleType,
    workspace: Workspace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    broken: list[str],
) -> None:
    values = yaml.safe_load(workspace.run_yaml.read_text(encoding="utf-8"))
    names = ["first", "second", "third"]
    configs = [str(write_yaml(workspace.root / f"{name}.yaml", values | {"name": name})) for name in names]
    started = []

    def fake_train(run: RunConfig, _: MachineConfig, __: torch.device) -> RunRecord:
        started.append(run.name)
        if run.name in broken:
            raise RuntimeError(f"{run.name} broke")
        return RunRecord(run.name, run.backbone, run.image_size, run.epochs, 6.5, 60.0, "abc1234")

    monkeypatch.chdir(workspace.root)
    monkeypatch.setattr(train_job, "train", fake_train)
    monkeypatch.setenv("BONEAGE_COMMIT", "abc1234")
    monkeypatch.setenv("BONEAGE_RUN_CONFIGS", json.dumps(configs))
    monkeypatch.setattr(sys, "argv", ["main.py", "--machine", str(workspace.machine_yaml), "--device", "cpu"])
    if broken == names:
        with pytest.raises(SystemExit):
            train_job.main()
    else:
        train_job.main()
    printed = capsys.readouterr()
    assert started == names
    assert f"{3 - len(broken)} of 3 runs finished, FAILED: {', '.join(broken)}" in printed.out
    assert "first broke" in printed.err


def test_the_train_bundle_carries_its_runs_and_the_split(pack: ModuleType) -> None:
    text = pack.build_bundle(REPO / "kaggle" / "train", "abc1234", ["configs/run4.yaml", "configs/run5_seed43.yaml"])
    assert "RUN_CONFIGS = ['configs/run4.yaml', 'configs/run5_seed43.yaml']" in text
    for name in ("splits/train_val_split.csv", "results/target_stats.json", "configs/run_base.yaml"):
        assert name in text
    with pytest.raises(FileNotFoundError, match="run9"):
        pack.build_bundle(REPO / "kaggle" / "train", "abc1234", ["configs/run4.yaml", "configs/run9.yaml"])


def test_packing_the_train_kernel_needs_a_run(pack: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["pack.py", "kaggle/train"])
    with pytest.raises(SystemExit):
        pack.main()


@pytest.mark.parametrize("kernel", ["prep", "train"])
def test_kernels_are_private_and_named_consistently(kernel: str) -> None:
    metadata = json.loads((REPO / "kaggle" / kernel / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["is_private"] is True
    assert metadata["id"].split("/")[1] == metadata["title"] == f"boneage-{kernel}"
    assert metadata["enable_gpu"] is (kernel == "train")
    assert metadata.get("machine_shape") == ("NvidiaTeslaT4" if kernel == "train" else None)


def test_training_uses_the_prep_output() -> None:
    metadata = json.loads((REPO / "kaggle" / "train" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["kernel_sources"] == ["adityajain1503/boneage-prep"]
    assert not [name for name in metadata["dataset_sources"] if "validation" in name]
