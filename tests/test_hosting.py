import hashlib
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from conftest import save_hand
from test_pack import load_script

REPO = Path(__file__).parents[1]
SHORT_DESCRIPTION_LIMIT = 60
ALLOWED_ENDINGS = {".py", ".css", ".yaml", ".json", ".md", ".txt", ""}


@pytest.fixture
def build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    script = load_script(REPO / "hosting" / "build.py")
    folders = [path for path in script.SHIPPED if (REPO / path).is_dir()]
    files = [Path(path) for path in script.SHIPPED if path not in folders]
    files += [path.relative_to(REPO) for name in folders for path in (REPO / name).glob("*.*") if path.is_file()]
    monkeypatch.setattr(script, "shipped_files", lambda: [path for path in files if path.suffix != ".jpg"])
    monkeypatch.setattr(script, "git", lambda *_: "abc1234")
    monkeypatch.setattr(script, "EXAMPLE_SOURCE", save_hand(tmp_path / "example.jpg"))
    return script


@pytest.fixture
def space(build: ModuleType, tmp_path: Path) -> Path:
    build.build_space(tmp_path / "space")
    return tmp_path / "space"


def test_the_page_starts_from_the_uploaded_files_alone(space: Path) -> None:
    command = "import app.online, boneage; print(boneage.__file__, app.online.ONLINE.example is not None)"
    result = subprocess.run([sys.executable, "-c", command], cwd=space, capture_output=True, text=True, check=True)
    assert str(space) in result.stdout and "True" in result.stdout


def test_the_space_holds_one_picture_and_no_model(space: Path) -> None:
    files = [path.relative_to(space) for path in space.rglob("*") if path.is_file()]
    assert [path.as_posix() for path in files if path.suffix not in ALLOWED_ENDINGS] == ["app/example_xray.jpg"]


def test_the_settings_match_the_pinned_versions(space: Path) -> None:
    readme = (space / "README.md").read_text(encoding="utf-8")
    settings = yaml.safe_load(readme.split("---")[1])
    pins = (REPO / "requirements.txt").read_text(encoding="utf-8").split()
    assert f"gradio=={settings['sdk_version']}" in pins
    assert (space / settings["app_file"]).is_file()
    assert len(settings["short_description"]) <= SHORT_DESCRIPTION_LIMIT
    assert "not a medical device" in readme and "6.1 months off on average" in readme and "`abc1234`" in readme
    online = (space / "requirements.txt").read_text(encoding="utf-8").split()
    assert set(online) < set(pins) and not [pin for pin in online if pin.startswith(("gradio=", "kaggle", "pytest"))]


def test_uncommitted_changes_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    script = load_script(REPO / "hosting" / "build.py")
    monkeypatch.setattr(script, "git", lambda *_: " M app/app.py")
    with pytest.raises(RuntimeError, match="Commit all changes first"):
        script.shipped_files()


def test_only_the_scored_model_is_collected(build: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "checkpoints" / "run4" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"another model")
    with pytest.raises(ValueError, match="not the model that was scored"):
        build.build_model(tmp_path / "model", tmp_path / "checkpoints")
    members = {"run4": hashlib.sha256(b"another model").hexdigest()}
    metrics = {"predictions": {"model": {"members": members}}}
    monkeypatch.setattr(build.json, "loads", lambda _: metrics)
    build.build_model(tmp_path / "model", tmp_path / "checkpoints")
    assert (tmp_path / "model" / "run4" / "best.pt").read_bytes() == b"another model"


def test_the_model_card_links_work_away_from_github(build: ModuleType) -> None:
    card = build.absolute_links((REPO / "MODEL_CARD.md").read_text(encoding="utf-8"))
    links = re.findall(r"\]\(([^)]+)\)", card)
    assert links and all(link.startswith("https://") for link in links)
    assert any("/raw/main/results/figures/" in link for link in links)


def test_the_card_header_is_valid(build: ModuleType) -> None:
    header = yaml.safe_load(build.MODEL_CARD_HEADER.split("---")[1])
    assert header["license"] == "other" and "not-for-clinical-use" in header["tags"]
