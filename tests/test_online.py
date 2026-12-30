import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from conftest import save_hand

from app import online
from app.app import THIS_COMPUTER, FinalScore, build_page
from boneage import predict
from boneage.predict import Estimate

SCORE = FinalScore(images=1425, error=6.1, young_bias=5.1)
ANSWER = Estimate(100.0, np.zeros((8, 8, 3), np.uint8), True)


def page_text(hosting: online.Hosting) -> str:
    return json.dumps(build_page(lambda *_: ANSWER, SCORE, hosting).config, default=str)


def test_each_version_of_the_page_says_where_uploads_go() -> None:
    on_the_web, on_this_computer = page_text(online.ONLINE), page_text(THIS_COMPUTER)
    assert "Uploads leave your computer" in on_the_web and "stay on this computer" not in on_the_web
    assert "stay on this computer" in on_this_computer and "Hugging Face" not in on_this_computer
    assert all("not a medical device" in text for text in (on_the_web, on_this_computer))


def test_a_broken_file_never_reaches_the_gpu(tmp_path: Path) -> None:
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"\x89PNG\r\n\x1a\nnot an image")
    calls: list[Path] = []
    with pytest.raises(FileNotFoundError):
        online.checked(lambda path, male: calls.append(path))(broken, True)
    assert calls == []


def test_a_good_file_is_passed_on(tmp_path: Path) -> None:
    xray = save_hand(tmp_path / "xray.png")
    assert online.checked(lambda path, male: (path, male))(xray, False) == (xray, False)


def test_huge_pictures_are_refused_before_decoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    xray = save_hand(tmp_path / "xray.png")
    height, width = predict.read_xray(xray).shape
    monkeypatch.setattr(predict, "MAX_PIXELS", height * width - 1)
    monkeypatch.setattr(predict, "read_grayscale", lambda _: pytest.fail("the picture was decoded"))
    with pytest.raises(FileNotFoundError, match="More than"):
        predict.read_xray(xray)


def test_an_answer_survives_the_trip_from_the_gpu_process() -> None:
    copy = pickle.loads(pickle.dumps(ANSWER))
    assert copy.months == ANSWER.months and np.array_equal(copy.picture, ANSWER.picture)


def test_the_model_is_downloaded_only_when_a_repository_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[str, str]] = []

    def download(repo: str, allow_patterns: str) -> str:
        asked.append((repo, allow_patterns))
        return "downloaded"

    monkeypatch.setattr(online, "snapshot_download", download)
    assert online.find_checkpoints(None) == Path("checkpoints")
    assert asked == []
    assert online.find_checkpoints("someone/model") == Path("downloaded")
    assert asked == [("someone/model", "*/best.pt")]
