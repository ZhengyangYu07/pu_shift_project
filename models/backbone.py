"""
ResNet18 Backbone for PU Learning
支持：
  - CIFAR10
  - CIFAR100
  - FashionMNIST
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet18

class ResNet18Backbone(nn.Module):
    def __init__(
        self,
        feature_dim: int = 128,
        dropout: float = 0.2,
        in_channels: int = 3,
    ):
        super().__init__()

        self.encoder = resnet18(weights=None)

        # CIFAR style
        self.encoder.conv1 = nn.Conv2d(
            in_channels,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.encoder.maxpool = nn.Identity()

        feat_dim = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()

        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(feat_dim, feature_dim)


    def forward(self, x):
        feat = self.encoder(x)
        feat = self.dropout(feat)
        feat = self.proj(feat)
        feat = F.normalize(feat, p=2, dim=1)
        return feat



def build_backbone(
    dataset: str = "cifar10",
    feature_dim: int = 128,
    dropout: float = None,
):

    dataset = dataset.lower()

    if dataset in {"mnist", "fmnist", "fashionmnist"}:
        in_channels = 1
        default_dropout = 0.1

    elif dataset == "cifar100":
        in_channels = 3
        default_dropout = 0.3

    else:
        in_channels = 3
        default_dropout = 0.2


    if dropout is None:
        dropout = default_dropout

    return ResNet18Backbone(
        feature_dim=feature_dim,
        dropout=dropout,
        in_channels=in_channels,
    )
