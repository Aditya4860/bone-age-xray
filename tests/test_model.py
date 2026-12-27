from dataclasses import replace
from pathlib import Path

import pytest
import torch

from boneage.config import load_run_config
from boneage.model import BoneAgeNet, build_model

CONFIGS = Path(__file__).parents[1] / "configs"
BACKBONES = ["resnet50.a1_in1k", "convnext_tiny.in12k_ft_in1k", "efficientnet_b3.ra2_in1k"]


@pytest.fixture
def images() -> torch.Tensor:
    return torch.randn(3, 1, 64, 64, generator=torch.Generator().manual_seed(42))


@pytest.mark.parametrize("backbone", BACKBONES)
def test_every_backbone_gives_one_number_per_image(backbone: str, images: torch.Tensor) -> None:
    model = BoneAgeNet(backbone, pretrained=False).eval()
    assert model(images, torch.ones(3, 1)).shape == (3,)


def test_sex_changes_the_prediction(images: torch.Tensor) -> None:
    torch.manual_seed(42)
    model = BoneAgeNet("resnet18", pretrained=False).eval()
    assert not torch.allclose(model(images, torch.ones(3, 1)), model(images, torch.zeros(3, 1)))


def test_without_the_sex_branch_sex_is_ignored(images: torch.Tensor) -> None:
    model = BoneAgeNet("resnet18", pretrained=False, use_sex=False).eval()
    assert model.sex is None
    assert torch.equal(model(images, torch.ones(3, 1)), model(images, torch.zeros(3, 1)))


def test_the_model_follows_the_run_config() -> None:
    config = replace(load_run_config(CONFIGS / "ablation_nosex.yaml"), backbone="resnet18", hidden=17, dropout=0.35)
    model = build_model(config, pretrained=False)
    assert model.sex is None
    assert model.head[0].out_features == 17
    assert model.head[2].p == 0.35
