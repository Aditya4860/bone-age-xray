import timm
import torch
from torch import nn

from boneage.config import RunConfig

IMAGE_CHANNELS = 1


class BoneAgeNet(nn.Module):
    """Predicts the standardised bone age from a grayscale X-ray and sex."""

    def __init__(
        self,
        backbone: str,
        pretrained: bool = True,
        sex_dim: int = 32,
        hidden: int = 256,
        dropout: float = 0.2,
        use_sex: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, in_chans=IMAGE_CHANNELS, num_classes=0)
        self.sex = nn.Sequential(nn.Linear(1, sex_dim), nn.ReLU()) if use_sex else None
        self.head = nn.Sequential(
            nn.Linear(self.backbone.num_features + (sex_dim if use_sex else 0), hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, image: torch.Tensor, male: torch.Tensor) -> torch.Tensor:
        features = self.backbone(image)
        if self.sex is not None:
            features = torch.cat([features, self.sex(male)], dim=1)
        return self.head(features).squeeze(1)


def build_model(config: RunConfig, pretrained: bool) -> BoneAgeNet:
    return BoneAgeNet(
        backbone=config.backbone,
        pretrained=pretrained,
        sex_dim=config.sex_dim,
        hidden=config.hidden,
        dropout=config.dropout,
        use_sex=config.use_sex,
    )
