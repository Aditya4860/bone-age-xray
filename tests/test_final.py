import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from conftest import IMAGE_SIZE, Workspace, build_workspace, draw_hand, write_yaml

from boneage import evaluate
from boneage.config import FinalConfig, View, load_final_config, load_prep_config, load_run_config
from boneage.data import TargetStats
from boneage.ensemble import average_months, predict_members
from boneage.train import build_loaders, train
from boneage.transforms import eval_transform, view_transform

REPO = Path(__file__).parents[1]
CPU = torch.device("cpu")
OFFICIAL_IMAGES = 10
VIEWS = (View(), View(shift_x=0.1), View(scale=0.9))
MEMBERS = ("first", "second")


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """Two trained members and a made-up official set with the real one's column names and spelling."""
    workspace = build_workspace(tmp_path_factory.mktemp("final") / "workspace")
    for seed, name in enumerate(MEMBERS, start=1):
        train(replace(workspace.run, name=name, seed=seed), workspace.machine, CPU)
    rng = np.random.default_rng(7)
    folder = workspace.root / "cache" / str(IMAGE_SIZE) / evaluate.OFFICIAL_SOURCE
    folder.mkdir()
    rows = []
    for image_id, months in zip(range(1, OFFICIAL_IMAGES + 1), rng.integers(12, 220, OFFICIAL_IMAGES), strict=True):
        cv2.imwrite(str(folder / f"{image_id}.png"), draw_hand(int(months), rng))
        rows.append(f"{image_id},{'TRUE' if image_id % 2 else 'FALSE'},{months}")
    lines = ["Image ID,male,Bone Age (months)", *rows]
    (workspace.root / "official.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return workspace


@pytest.fixture
def final(trained: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FinalConfig:
    monkeypatch.setenv("BONEAGE_COMMIT", "abc1234")
    return FinalConfig(
        frozen=True,
        members=MEMBERS,
        views=VIEWS,
        official_csv=trained.root / "official.csv",
        official_images=OFFICIAL_IMAGES,
        output_dir=tmp_path / "outputs" / "final",
        metrics_json=tmp_path / "results" / "final_metrics.json",
    )


def forbid(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    for name in names:

        def refuse(*_: object, name: str = name) -> None:
            raise AssertionError(f"{name} must not be called")

        monkeypatch.setattr(evaluate, name, refuse)


def test_views_move_the_image_and_the_original_is_untouched(workspace: Workspace) -> None:
    run = replace(workspace.run, pixel_mean=0.0, pixel_std=1.0)
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 1), np.uint8)
    image[30:34, 20:24] = 255
    original = view_transform(run, View())(image=image)["image"]
    assert np.array_equal(original, eval_transform(run)(image=image)["image"])
    moved = view_transform(run, View(shift_x=0.125))(image=image)["image"]
    assert np.allclose(moved[:, 8:], original[:, :-8], atol=1e-3)
    assert not np.allclose(moved, original)
    solid = np.full((IMAGE_SIZE, IMAGE_SIZE, 1), 255, np.uint8)
    smaller = view_transform(run, View(scale=0.5))(image=solid)["image"]
    assert smaller.mean() == pytest.approx(0.25, abs=0.03)
    assert np.array_equal(view_transform(run, View(scale=0.5))(image=solid)["image"], smaller)


def test_one_member_without_copies_gives_its_saved_predictions(trained: Workspace, final: FinalConfig) -> None:
    labels = evaluate.select_fold(*evaluate.load_labels_and_split(trained.machine), evaluate.VAL_FOLD)
    table = predict_members(final, labels, evaluate.IMAGE_SOURCE, trained.machine, CPU)
    for member in MEMBERS:
        saved = pd.read_csv(trained.root / "outputs" / member / "val_predictions.csv")
        assert table["id"].tolist() == saved["id"].tolist()
        assert average_months(table, (member,), 1).to_numpy() == pytest.approx(saved["predicted"], abs=2e-3)
    assert not np.allclose(table["first_view0"], table["first_view1"])


def test_averages_count_every_member_and_view_equally() -> None:
    table = pd.DataFrame({"a_view0": [1.0], "a_view1": [2.0], "b_view0": [5.0], "b_view1": [12.0]})
    assert average_months(table, ("a", "b"), 2).tolist() == [5.0]
    assert average_months(table, ("a", "b"), 1).tolist() == [3.0]
    assert average_months(table, ("b",), 2).tolist() == [8.5]


def test_each_extra_is_compared_with_the_version_it_builds_on(final: FinalConfig) -> None:
    rng = np.random.default_rng(0)
    truth = pd.Series(rng.uniform(20, 200, 800))
    table = pd.DataFrame({"id": range(800)})
    for member in MEMBERS:
        steady = rng.normal(0, 6, 800)
        for view in range(len(VIEWS)):
            table[f"{member}_view{view}"] = truth + steady + rng.normal(0, 0.1, 800)
    result = evaluate.compare_averages(table, truth, final)
    assert result["compared_with"].to_dict() == {
        "first alone": "",
        "second alone": "",
        "first with copies": "first alone",
        "all members": "first alone",
        "all members with copies": "all members",
    }
    assert result.loc["all members", "high"] < 0
    assert result.loc["all members with copies", "difference"] == pytest.approx(0, abs=0.05)
    expected = result.loc["all members", "mae"] - result.loc["first alone", "mae"]
    assert result.loc["all members", "difference"] == pytest.approx(expected)


def test_scoring_batches_respect_the_machine_limit(workspace: Workspace) -> None:
    stats = TargetStats.load(workspace.machine.target_stats_json)
    for limit, expected in ((3, 3), (None, 16), (500, 16)):
        machine = replace(workspace.machine, eval_batch_limit=limit)
        train_loader, val_loader = build_loaders(workspace.run, machine, stats, pin_memory=False)
        assert (train_loader.batch_size, val_loader.batch_size) == (8, expected)


def test_the_official_score_is_right_and_predictions_come_before_ages(
    trained: Workspace, final: FinalConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_ages = evaluate.load_official_ages

    def check_then_read(config: FinalConfig) -> pd.DataFrame:
        saved = pd.read_csv(config.output_dir / "member_predictions.csv")
        assert "boneage" not in saved
        assert saved.notna().all(axis=None)
        assert not config.metrics_json.exists()
        return read_ages(config)

    monkeypatch.setattr(evaluate, "load_official_ages", check_then_read)
    metrics = evaluate.score_official(final, trained.machine, CPU)
    assert json.loads(final.metrics_json.read_text(encoding="utf-8")) == metrics

    ages = pd.read_csv(final.official_csv).set_index("Image ID")["Bone Age (months)"]
    saved = pd.read_csv(final.output_dir / "member_predictions.csv").set_index("id")
    columns = [f"{member}_view{view}" for member in MEMBERS for view in range(len(VIEWS))]
    assert metrics["final_model"]["mae"] == pytest.approx((saved[columns].mean(axis=1) - ages).abs().mean(), abs=1e-3)
    assert metrics["single_models_mae"]["second"] == pytest.approx(
        (saved["second_view0"] - ages).abs().mean(), abs=1e-3
    )
    assert metrics["images"] == metrics["final_model"]["groups"]["all"]["images"] == OFFICIAL_IMAGES
    assert metrics["final_model"]["groups"]["boys"]["images"] == OFFICIAL_IMAGES // 2
    assert metrics["predictions"]["commit"] == "abc1234"

    labels, split = pd.read_csv(trained.root / "labels.csv"), pd.read_csv(trained.root / "split.csv")
    training = labels[labels["id"].isin(split.loc[split["fold"] == "train", "id"])]
    guess = saved["male"].map(training.groupby("male")["boneage"].mean())
    assert metrics["baseline"]["mae"] == pytest.approx((guess - ages).abs().mean(), abs=1e-3)


def test_inputs_never_contain_the_ages(final: FinalConfig) -> None:
    inputs = evaluate.load_official_inputs(final)
    assert inputs.columns.tolist() == ["id", "male"]
    assert inputs["male"].tolist() == [True, False] * (OFFICIAL_IMAGES // 2)


def test_the_official_set_is_scored_only_once(
    trained: Workspace, final: FinalConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluate.score_official(final, trained.machine, CPU)
    before = final.metrics_json.read_bytes()
    forbid(monkeypatch, "predict_members", "load_official_inputs", "load_official_ages")
    with pytest.raises(RuntimeError, match="already scored"):
        evaluate.score_official(final, trained.machine, CPU)
    assert final.metrics_json.read_bytes() == before


@pytest.mark.parametrize(
    ("frozen", "commit", "message"), [(False, "abc1234", "frozen"), (True, "abc1234-dirty", "Commit")]
)
def test_nothing_is_read_before_the_model_is_frozen_and_committed(
    trained: Workspace, final: FinalConfig, monkeypatch: pytest.MonkeyPatch, frozen: bool, commit: str, message: str
) -> None:
    monkeypatch.setenv("BONEAGE_COMMIT", commit)
    forbid(monkeypatch, "predict_members", "load_official_inputs", "load_official_ages")
    with pytest.raises(RuntimeError, match=message):
        evaluate.score_official(replace(final, frozen=frozen), trained.machine, CPU)
    assert not final.output_dir.exists()


def test_after_a_crash_only_the_arithmetic_is_repeated(
    trained: Workspace, final: FinalConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as broken:
        broken.setattr(evaluate, "mean_age_by_sex", lambda _: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            evaluate.score_official(final, trained.machine, CPU)
    predictions = (final.output_dir / "member_predictions.csv").read_bytes()
    record = json.loads((final.output_dir / "record.json").read_text(encoding="utf-8"))
    forbid(monkeypatch, "predict_members", "load_official_inputs")
    metrics = evaluate.score_official(final, trained.machine, CPU)
    assert (final.output_dir / "member_predictions.csv").read_bytes() == predictions
    assert metrics["predictions"] == record
    assert record["ages_first_read_at"]


def test_saved_official_predictions_cannot_be_swapped_for_another_model(trained: Workspace, final: FinalConfig) -> None:
    evaluate.predict_official(final, trained.machine, CPU)
    for other in (replace(final, members=("second",)), replace(final, views=VIEWS[:1])):
        with pytest.raises(RuntimeError, match="different model"):
            evaluate.score_official(other, trained.machine, CPU)


def test_a_wrong_official_file_is_refused(final: FinalConfig, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Expected 11"):
        evaluate.load_official_inputs(replace(final, official_images=11))
    table = pd.read_csv(final.official_csv)
    gaps = tmp_path / "gaps.csv"
    table.astype({"Bone Age (months)": "float"}).replace({"Bone Age (months)": {table.iloc[0, 2]: np.nan}}).to_csv(
        gaps, index=False
    )
    with pytest.raises(ValueError, match="no bone age"):
        evaluate.load_official_ages(replace(final, official_csv=gaps))


def test_the_commands_run_from_start_to_finish(trained: Workspace, final: FinalConfig, tmp_path: Path) -> None:
    values = asdict(final) | {"members": list(MEMBERS), "views": [asdict(view) for view in VIEWS]}
    values |= {name: str(values[name]) for name in ("official_csv", "output_dir", "metrics_json")}
    config = write_yaml(tmp_path / "final.yaml", values)
    assert load_final_config(config) == final
    command = [sys.executable, "-m", "boneage.evaluate", "--final-config", str(config), "--device", "cpu"]
    command += ["--machine", str(trained.machine_yaml)]
    environment = os.environ | {"BONEAGE_COMMIT": "abc1234"}
    runs = [
        subprocess.run([*command, flag], cwd=REPO, env=environment, capture_output=True, text=True)
        for flag in ("--averages", "--final", "--final")
    ]
    assert "all members with copies" in runs[0].stdout, runs[0].stderr
    assert "on 10 official images" in runs[1].stdout, runs[1].stderr
    assert runs[2].returncode != 0
    assert "already scored" in runs[2].stderr


def test_the_runs_to_compare_can_be_chosen_but_not_for_the_final_score(
    trained: Workspace, final: FinalConfig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    alone = replace(final, members=MEMBERS[:1])
    compared: list[tuple[str, ...]] = []
    monkeypatch.setattr(evaluate, "load_final_config", lambda _: alone)
    monkeypatch.setattr(
        evaluate, "score_averages", lambda config, *_: compared.append(config.members) or pd.DataFrame()
    )
    forbid(monkeypatch, "score_official")
    command = ["evaluate", "--machine", str(trained.machine_yaml), "--device", "cpu"]
    for chosen in ([], ["--members", *MEMBERS]):
        monkeypatch.setattr(sys, "argv", [*command, "--averages", *chosen])
        evaluate.main()
    assert compared == [MEMBERS[:1], MEMBERS]
    monkeypatch.setattr(sys, "argv", [*command, "--final", "--members", *MEMBERS])
    with pytest.raises(SystemExit):
        evaluate.main()
    assert "--averages" in capsys.readouterr().err


def test_the_seed_runs_repeat_run_4_with_other_seeds() -> None:
    names = ("run4", "run5_seed43", "run5_seed44")
    runs = [asdict(load_run_config(REPO / "configs" / f"{name}.yaml")) for name in names]
    assert len({run.pop("seed") for run in runs}) == len({run.pop("name") for run in runs}) == len(runs)
    assert all(run == runs[0] for run in runs)


def test_the_real_final_model_is_run_4_with_five_views() -> None:
    config = load_final_config(REPO / "configs" / "final.yaml")
    assert config.frozen
    assert config.members == ("run4",)
    assert len(config.views) == 5
    reference = load_run_config(REPO / "configs" / f"{config.members[0]}.yaml")
    for view in config.views:
        assert max(abs(view.shift_x), abs(view.shift_y)) <= reference.shift_limit
        assert abs(view.scale - 1) <= reference.scale_limit


def test_only_the_final_config_names_the_official_labels() -> None:
    named = [path.name for path in (REPO / "configs").glob("*.yaml") if "Validation Dataset" in path.read_text("utf-8")]
    assert named == ["final.yaml"]


def test_the_laptop_resizes_the_official_images_exactly_as_kaggle_did() -> None:
    local, remote = (load_prep_config(REPO / "configs" / name) for name in ("prep_val.yaml", "prep_kaggle.yaml"))
    assert [source.name for source in local.sources] == [evaluate.OFFICIAL_SOURCE]
    assert local.sources[0].expected_count == remote.sources[1].expected_count
    assert (local.sizes, local.clahe) == (remote.sizes, remote.clahe)
