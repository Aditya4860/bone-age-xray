import importlib

import pytest

MODULES = [
    "config",
    "data",
    "preprocess",
    "transforms",
    "model",
    "train",
    "evaluate",
    "external",
    "gradcam",
    "baseline",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(f"boneage.{name}")
