from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from conftest import IMAGE_SIZE, Workspace, build_workspace, draw_hand

from boneage.config import FinalConfig, View, load_final_config
from boneage.data import read_grayscale
from boneage.ensemble import average_months, predict_members
from boneage.gradcam import draw_tile
from boneage.predict import BoneAgePredictor, is_colourful
from boneage.train import train

REPO = Path(__file__).parents[1]
CPU = torch.device("cpu")
VIEWS = (View(), View(shift_x=0.1), View(scale=0.9))
MEMBERS = ("first", "second")
IMAGE_ID = 2003


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    workspace = build_workspace(tmp_path_factory.mktemp("predict") / "workspace")
    for seed, name in enumerate(MEMBERS, start=1):
        train(replace(workspace.run, name=name, seed=seed), workspace.machine, CPU)
    return workspace


@pytest.fixture(scope="module")
def config() -> FinalConfig:
    return replace(load_final_config(REPO / "configs" / "final.yaml"), members=MEMBERS, views=VIEWS)


@pytest.fixture(scope="module")
def predictor(trained: Workspace, config: FinalConfig) -> BoneAgePredictor:
    return BoneAgePredictor(config, trained.machine, CPU)


def cached_image(workspace: Workspace) -> Path:
    return workspace.root / "cache" / str(IMAGE_SIZE) / "rsna_train" / f"{IMAGE_ID}.png"


@pytest.mark.parametrize("male", [True, False])
def test_one_xray_gets_the_same_answer_as_in_the_final_scoring(
    trained: Workspace, config: FinalConfig, predictor: BoneAgePredictor, male: bool
) -> None:
    labels = pd.DataFrame({"id": [IMAGE_ID], "male": [male]})
    table = predict_members(config, labels, "rsna_train", trained.machine, CPU)
    expected = average_months(table, MEMBERS, len(VIEWS)).item()
    assert predictor.estimate(cached_image(trained), male).months == pytest.approx(expected, abs=1e-3)


def test_the_sex_changes_the_answer(trained: Workspace, predictor: BoneAgePredictor) -> None:
    girl, boy = (predictor.estimate(cached_image(trained), male).months for male in (False, True))
    assert girl != boy


def test_a_large_narrow_xray_is_padded_and_resized_like_the_training_images(
    trained: Workspace, predictor: BoneAgePredictor, tmp_path: Path
) -> None:
    small = read_grayscale(cached_image(trained))
    small[:, : IMAGE_SIZE // 4] = small[:, -IMAGE_SIZE // 4 :] = 0
    cv2.imwrite(str(tmp_path / "square.png"), small)
    narrow = small[:, IMAGE_SIZE // 4 : -IMAGE_SIZE // 4]
    cv2.imwrite(str(tmp_path / "narrow.png"), cv2.resize(narrow, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    square, enlarged = (predictor.estimate(tmp_path / f"{name}.png", True) for name in ("square", "narrow"))
    assert enlarged.months == pytest.approx(square.months, abs=1e-3)
    assert np.array_equal(enlarged.picture, square.picture)


def test_the_picture_is_the_gallery_picture_in_rgb(
    trained: Workspace, predictor: BoneAgePredictor, monkeypatch: pytest.MonkeyPatch
) -> None:
    heat = np.linspace(0, 1, IMAGE_SIZE**2, dtype=np.float32).reshape(IMAGE_SIZE, IMAGE_SIZE)
    monkeypatch.setattr("boneage.predict.heatmap", lambda *_: heat)
    picture = predictor.estimate(cached_image(trained), True).picture
    tile = draw_tile(read_grayscale(cached_image(trained)), heat, None, "")
    enlarged = cv2.resize(picture, (256, 256), interpolation=cv2.INTER_AREA)
    assert picture.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert np.array_equal(cv2.cvtColor(enlarged, cv2.COLOR_RGB2BGR), tile[:256, 256:])


def write_picture(folder: Path, change: Callable[[np.ndarray], np.ndarray]) -> Path:
    grey = cv2.cvtColor(draw_hand(120, np.random.default_rng(3)), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(folder / "picture.png"), change(grey).astype(np.uint8))
    return folder / "picture.png"


def test_colour_pictures_are_told_from_xrays(tmp_path: Path) -> None:
    assert not is_colourful(write_picture(tmp_path, lambda image: image))
    assert is_colourful(write_picture(tmp_path, lambda image: image * np.array([0.3, 0.6, 1.0])))


@pytest.mark.parametrize(("hand", "colourful", "plausible"), [(1, False, True), (None, False, False), (1, True, False)])
def test_a_colour_picture_or_a_missing_hand_is_not_plausible(
    trained: Workspace,
    predictor: BoneAgePredictor,
    monkeypatch: pytest.MonkeyPatch,
    hand: int | None,
    colourful: bool,
    plausible: bool,
) -> None:
    monkeypatch.setattr("boneage.predict.find_hand", lambda _: hand)
    monkeypatch.setattr("boneage.predict.is_colourful", lambda _: colourful)
    assert predictor.estimate(cached_image(trained), True).plausible is plausible


def test_files_with_non_english_names_are_read(trained: Workspace, tmp_path: Path) -> None:
    copy = tmp_path / "Röntgen 手.png"
    copy.write_bytes(cached_image(trained).read_bytes())
    assert np.array_equal(read_grayscale(copy), cv2.imread(str(cached_image(trained)), cv2.IMREAD_GRAYSCALE))


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_a_file_that_is_not_an_image_is_reported(predictor: BoneAgePredictor, tmp_path: Path, content: bytes) -> None:
    (tmp_path / "broken.png").write_bytes(content)
    with pytest.raises(FileNotFoundError, match="Cannot read image"):
        predictor.estimate(tmp_path / "broken.png", True)
