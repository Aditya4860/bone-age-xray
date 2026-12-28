import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import Workspace, write_yaml

import boneage.train as training
from boneage.config import load_machine_config, load_run_config
from boneage.data import TargetStats
from boneage.model import build_model
from boneage.runlog import RunRecord

REPO = Path(__file__).parents[1]
CONFIGS = REPO / "configs"
CPU = torch.device("cpu")
RUN_NAMES = [
    "run1",
    "run2",
    "run3_convnext_tiny",
    "run3_efficientnet_b3",
    "run4",
    "run5_seed43",
    "run5_seed44",
    "ablation_nosex",
    "ablation_size256",
    "ablation_clahe",
]


def read_history(workspace: Workspace) -> pd.DataFrame:
    return pd.read_csv(workspace.root / "outputs" / "smoke" / "history.csv")


def wait_until_readable(path: Path, seconds: float = 10) -> None:
    """Windows can keep a killed process's files locked for a moment."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            path.open("rb").close()
            return
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def test_smoke_two_epochs_on_cpu(workspace: Workspace) -> None:
    record = training.train(workspace.run, workspace.machine, CPU)
    history = read_history(workspace)
    assert history["epoch"].tolist() == [1, 2]
    assert history["train_loss"].iloc[1] < history["train_loss"].iloc[0]
    assert record.best_mae == pytest.approx(history["val_mae"].min(), abs=1e-3)
    assert RunRecord.load(workspace.root / "outputs" / "smoke" / "summary.json") == record


def test_the_best_checkpoint_reproduces_the_saved_predictions(workspace: Workspace) -> None:
    training.train(workspace.run, workspace.machine, CPU)
    best = torch.load(workspace.root / "checkpoints" / "smoke" / "best.pt", weights_only=True)
    saved = pd.read_csv(workspace.root / "outputs" / "smoke" / "val_predictions.csv")
    run, stats = workspace.run, TargetStats(**best["target_stats"])
    assert training.RunConfig(**best["run"]) == run
    assert (saved["predicted"] - saved["boneage"]).abs().mean() == pytest.approx(best["val_mae"], abs=1e-3)
    session = training.build_session(run, CPU, pretrained=False)
    session.model = build_model(run, pretrained=False)
    session.model.load_state_dict(best["model"])
    _, val_loader = training.build_loaders(run, workspace.machine, stats, pin_memory=False)
    predicted = training.predict_months(session, val_loader, stats)
    np.testing.assert_allclose(predicted, saved["predicted"], atol=1e-2)
    labels = pd.read_csv(workspace.root / "labels.csv").set_index("id").loc[saved["id"]]
    assert labels["boneage"].tolist() == saved["boneage"].tolist()
    assert labels["male"].tolist() == saved["male"].tolist()


def test_a_resumed_run_matches_an_uninterrupted_one(
    make_workspace: Callable[[str], Workspace], monkeypatch: pytest.MonkeyPatch
) -> None:
    whole, stopped = make_workspace("whole"), make_workspace("stopped")
    run = replace(whole.run, epochs=3)
    training.train(run, whole.machine, CPU)

    original = training.train_one_epoch

    def stop_in_epoch_two(*arguments: object) -> float:
        if arguments[-1] == 2:
            raise KeyboardInterrupt
        return original(*arguments)

    monkeypatch.setattr(training, "train_one_epoch", stop_in_epoch_two)
    with pytest.raises(KeyboardInterrupt):
        training.train(run, stopped.machine, CPU)
    assert read_history(stopped)["epoch"].tolist() == [1]
    monkeypatch.setattr(training, "train_one_epoch", original)
    training.train(run, stopped.machine, CPU)

    numbers = ["epoch", "train_loss", "train_mae", "val_mae"]
    pd.testing.assert_frame_equal(read_history(whole)[numbers], read_history(stopped)[numbers], rtol=1e-6)


def test_a_killed_process_continues_from_the_right_epoch(workspace: Workspace) -> None:
    epochs = 5
    values = yaml.safe_load(workspace.run_yaml.read_text(encoding="utf-8"))
    write_yaml(workspace.run_yaml, values | {"epochs": epochs})
    command = [sys.executable, "-m", "boneage.train", "--config", str(workspace.run_yaml)]
    command += ["--machine", str(workspace.machine_yaml), "--device", "cpu"]
    last_path = workspace.root / "checkpoints" / "smoke" / "last.pt"

    process = subprocess.Popen(command, cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 120
    while not last_path.exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    process.kill()
    process.wait()
    wait_until_readable(last_path)
    finished = len(torch.load(last_path, weights_only=True)["history"])
    assert 1 <= finished < epochs

    second = subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=True)
    assert f"resuming after epoch {finished}" in second.stdout
    assert f"epoch {finished}/{epochs}" not in second.stdout
    assert f"epoch {finished + 1}/{epochs}" in second.stdout
    assert read_history(workspace)["epoch"].tolist() == list(range(1, epochs + 1))


def test_resuming_with_changed_settings_is_refused(workspace: Workspace) -> None:
    training.train(workspace.run, workspace.machine, CPU)
    with pytest.raises(ValueError, match="learning_rate"):
        training.train(replace(workspace.run, learning_rate=0.5), workspace.machine, CPU)


def test_a_missing_image_stops_the_run(workspace: Workspace) -> None:
    next((workspace.root / "cache" / "64" / "rsna_train").glob("*.png")).unlink()
    with pytest.raises(FileNotFoundError, match="1 labelled images"):
        training.train(workspace.run, workspace.machine, CPU)


def test_an_invalid_loss_stops_the_run(workspace: Workspace) -> None:
    session = training.build_session(workspace.run, CPU, pretrained=False)
    with torch.no_grad():
        session.model.head[-1].bias.fill_(float("nan"))
    stats = TargetStats.load(workspace.machine.target_stats_json)
    train_loader, _ = training.build_loaders(workspace.run, workspace.machine, stats, pin_memory=False)
    with pytest.raises(FloatingPointError, match="epoch 1"):
        training.train_one_epoch(session, train_loader, workspace.run, 1)


def test_workers_do_not_repeat_each_other(workspace: Workspace) -> None:
    run = replace(workspace.run, batch_size=1)
    stats = TargetStats.load(workspace.machine.target_stats_json)
    machine = replace(workspace.machine, workers=2)
    train_loader, _ = training.build_loaders(run, machine, stats, pin_memory=False)
    dataset = train_loader.dataset
    dataset.ids = np.full_like(dataset.ids, dataset.ids[0])

    def first_images() -> list[torch.Tensor]:
        training.reseed_epoch(train_loader, run, 1)
        batches = iter(train_loader)
        return [next(batches)[0] for _ in range(4)]

    images = first_images()
    assert not any(torch.equal(images[i], images[j]) for i in range(4) for j in range(i))
    assert all(torch.equal(first, again) for first, again in zip(images, first_images(), strict=True))


def test_chunks_give_the_same_training_as_whole_batches(workspace: Workspace) -> None:
    run = replace(workspace.run, backbone="convnext_atto", dropout=0.0)
    stats = TargetStats.load(workspace.machine.target_stats_json)
    results = {}
    for chunk_size in (None, 8, 2):
        torch.manual_seed(42)
        session = training.build_session(run, CPU, pretrained=False)
        train_loader, _ = training.build_loaders(run, workspace.machine, stats, pin_memory=False)
        training.reseed_epoch(train_loader, run, 1)
        loss = training.train_one_epoch(session, train_loader, replace(run, chunk_size=chunk_size), 1)
        weights = torch.cat([parameter.detach().flatten() for parameter in session.model.parameters()])
        results[chunk_size] = (loss, weights)
    assert results[8][0] == results[None][0]
    assert torch.equal(results[8][1], results[None][1])
    assert results[2][0] == pytest.approx(results[None][0], rel=1e-3)
    torch.testing.assert_close(results[2][1], results[None][1], rtol=1e-3, atol=1e-4)


def test_a_chunk_size_that_does_not_divide_the_batch_is_refused(workspace: Workspace) -> None:
    with pytest.raises(ValueError, match="multiple of chunk_size"):
        replace(workspace.run, chunk_size=3)


def test_the_learning_rate_warms_up_then_falls() -> None:
    factors = [training.learning_rate_factor(step, 10, 100) for step in range(100)]
    assert factors[0] == pytest.approx(0.1)
    assert factors[9] == factors[10] == 1.0
    assert np.all(np.diff(factors[:10]) > 0)
    assert np.all(np.diff(factors[10:]) < 0)
    assert 0 < factors[-1] < 0.01


@pytest.mark.parametrize("name", RUN_NAMES)
def test_every_run_config_loads_with_the_right_types(name: str) -> None:
    run = load_run_config(CONFIGS / f"{name}.yaml")
    assert run.name == name
    assert run.cache_size in (384, 512)
    for field, expected in type(run).__annotations__.items():
        assert isinstance(getattr(run, field), expected), field


def test_no_run_config_is_left_out() -> None:
    found = {path.stem for pattern in ("run?*.yaml", "ablation_*.yaml") for path in CONFIGS.glob(pattern)}
    assert found - {"run_base"} == set(RUN_NAMES)


def test_ablations_change_only_what_they_test() -> None:
    reference = load_run_config(CONFIGS / "run3_convnext_tiny.yaml")
    changes = {
        "ablation_nosex": {"use_sex"},
        "ablation_size256": {"image_size", "cache_size"},
        "ablation_clahe": {"clahe", "pixel_mean", "pixel_std"},
    }
    for name, expected in changes.items():
        other = load_run_config(CONFIGS / f"{name}.yaml")
        different = {
            field for field in type(other).__annotations__ if getattr(other, field) != getattr(reference, field)
        }
        assert different - {"name"} == expected


def test_training_only_knows_the_training_images() -> None:
    assert training.IMAGE_SOURCE == "rsna_train"
    for name in ("machine_local", "machine_kaggle"):
        machine = load_machine_config(CONFIGS / f"{name}.yaml")
        assert not any("validation" in str(path) or "rsna_val" in str(path) for path in machine.train_csv)
