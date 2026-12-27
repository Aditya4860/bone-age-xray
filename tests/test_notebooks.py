import json
from pathlib import Path

NOTEBOOK_DIR = Path(__file__).parents[1] / "notebooks"


def cells_with_outputs(notebook: Path) -> int:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return sum(bool(cell.get("outputs")) for cell in cells)


def test_notebooks_have_no_saved_outputs() -> None:
    saved = {path.name: cells_with_outputs(path) for path in NOTEBOOK_DIR.glob("*.ipynb")}
    assert not {name: count for name, count in saved.items() if count}, "clear outputs: they can contain X-rays"
