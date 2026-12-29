import json
import os
import re
from collections.abc import Iterator
from pathlib import Path

import cv2
import gradio as gr
import httpx
import numpy as np
import pytest
from conftest import draw_hand
from gradio_client import Client, handle_file

from app.app import (
    CAUTION,
    HOST,
    NO_SEX,
    NO_XRAY,
    UNREADABLE,
    FinalScore,
    age_text,
    build_page,
    describe,
    load_final_score,
    make_responder,
    make_theme,
    note,
    ruler_position,
    upload_folder,
)
from boneage.data import read_grayscale
from boneage.predict import Estimate

REPO = Path(__file__).parents[1]
SCORE = FinalScore(images=1425, error=6.1, young_bias=5.1)
PICTURE = np.zeros((8, 8, 3), np.uint8)


def answer(months: float, plausible: bool = True) -> Estimate:
    return Estimate(months, PICTURE, plausible)


@pytest.mark.parametrize(
    ("months", "text"),
    [
        (124.4, "10 years 4 months"),
        (13.2, "1 year 1 month"),
        (11.6, "1 year 0 months"),
        (143.7, "12 years 0 months"),
        (7.0, "0 years 7 months"),
        (-3.0, "0 years 0 months"),
    ],
)
def test_ages_are_written_in_years_and_months(months: float, text: str) -> None:
    assert age_text(months) == text


def test_the_ruler_runs_from_birth_to_19_years() -> None:
    assert [ruler_position(months) for months in (-5, 0, 114, 228, 300)] == [0, 0, 50, 100, 100]


def test_the_band_on_the_ruler_is_the_typical_error() -> None:
    low, width, mark = map(float, re.findall(r"(?:left|width):([\d.]+)%", describe(answer(114), SCORE))[:3])
    assert mark == 50
    assert low + width / 2 == pytest.approx(mark, abs=0.01)
    assert width == pytest.approx(100 * 2 * SCORE.error / 228, abs=0.02)


def test_the_answer_states_the_age_and_the_typical_error() -> None:
    text = describe(answer(124.4), SCORE)
    assert "10 years 4 months" in text and "124 months in total" in text
    assert "1,425 test X-rays" in text and "6.1 months off on average" in text


def test_only_implausible_pictures_get_the_caution() -> None:
    assert CAUTION not in describe(answer(100), SCORE)
    assert CAUTION in describe(answer(100, plausible=False), SCORE)


def test_the_sex_reaches_the_model() -> None:
    seen = []
    respond = make_responder(lambda path, male: seen.append((path, male)) or answer(100), SCORE)
    respond("a.png", "Girl")
    respond("b.png", "Boy")
    assert seen == [(Path("a.png"), False), (Path("b.png"), True)]


@pytest.mark.parametrize(("xray", "sex", "message"), [(None, "Girl", NO_XRAY), ("a.png", None, NO_SEX)])
def test_missing_input_is_explained(xray: str | None, sex: str | None, message: str) -> None:
    def refuse(*_: object) -> Estimate:
        raise AssertionError("the model must not run")

    assert make_responder(refuse, SCORE)(xray, sex) == (note(message), None)


def test_an_unreadable_file_is_explained() -> None:
    def fail(path: Path, _: bool) -> Estimate:
        raise FileNotFoundError(path)

    assert make_responder(fail, SCORE)("a.svg", "Girl") == (note(UNREADABLE), None)


def test_the_page_says_it_is_not_a_medical_device_and_sends_no_statistics() -> None:
    page = build_page(lambda *_: answer(100), SCORE)
    text = json.dumps(page.get_config_file(), default=str)
    assert "not a medical device" in text and "not for clinical use" in text
    assert "5 months too old on average" in text
    assert not page.analytics_enabled and page.delete_cache
    sex = next(block for block in page.blocks.values() if isinstance(block, gr.Radio))
    assert sex.value is None


def test_the_theme_loads_no_fonts_from_the_internet() -> None:
    assert make_theme()._stylesheets == []


def test_the_real_final_score_can_be_shown() -> None:
    score = load_final_score(REPO / "results" / "final_metrics.json")
    assert score == FinalScore(images=1425, error=6.139, young_bias=5.139)


def test_copies_of_uploads_are_deleted_even_after_a_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRADIO_TEMP_DIR", "")
    folder = tmp_path / "uploads"
    folder.mkdir()
    (folder / "left_behind.png").touch()
    with pytest.raises(KeyboardInterrupt), upload_folder(folder):
        assert os.environ["GRADIO_TEMP_DIR"] == str(folder)
        assert list(folder.iterdir()) == []
        (folder / "new.png").touch()
        raise KeyboardInterrupt
    assert not folder.exists()


@pytest.fixture
def running_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Client, list[bytes]]]:
    """The page on a local port, with a stand-in for the model that records the bytes of each file it is given."""
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "uploads"))
    received: list[bytes] = []

    def estimate(path: Path, _: bool) -> Estimate:
        read_grayscale(path)
        received.append(path.read_bytes())
        return answer(124)

    page = build_page(estimate, SCORE)
    _, url, _ = page.launch(server_name=HOST, prevent_thread_lock=True, quiet=True)
    yield Client(url, verbose=False), received
    page.close()


@pytest.fixture
def xray(tmp_path: Path) -> Path:
    cv2.imwrite(str(tmp_path / "xray.png"), draw_hand(100, np.random.default_rng(5)))
    return tmp_path / "xray.png"


def test_an_upload_reaches_the_model_unchanged(running_page: tuple[Client, list[bytes]], xray: Path) -> None:
    client, received = running_page
    text, _ = client.predict(handle_file(str(xray)), "Girl", api_name="/estimate")
    assert received == [xray.read_bytes()]
    assert "10 years 4 months" in text


def test_a_broken_upload_gets_the_clear_message(running_page: tuple[Client, list[bytes]], tmp_path: Path) -> None:
    client, received = running_page
    (tmp_path / "broken.png").write_text("not an image", encoding="utf-8")
    text, picture = client.predict(handle_file(str(tmp_path / "broken.png")), "Girl", api_name="/estimate")
    assert (text, picture, received) == (note(UNREADABLE), None, [])


def test_files_that_were_not_uploaded_are_refused(running_page: tuple[Client, list[bytes]], xray: Path) -> None:
    client, received = running_page
    request = {"path": str(xray), "meta": {"_type": "gradio.FileData"}}
    started = httpx.post(f"{client.src}gradio_api/call/estimate", json={"data": [request, "Girl"]})
    if started.is_success:
        reply = httpx.get(f"{client.src}gradio_api/call/estimate/{started.json()['event_id']}", timeout=30).text
        assert "event: error" in reply
    assert received == []
