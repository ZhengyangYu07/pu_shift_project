"""
分类头 + 完整 PU 分类器（backbone + head）

通过 dataset 参数自动选择对应的 backbone（CIFARBackbone / STLBackbone）。
"""

import torch
import torch.nn as nn

from models.backbone import build_backbone
from utils.rff import RandomFourierFeatures


class ClassificationHead(nn.Module):
    """
    简单的 MLP 分类头：feature_dim → 1（sigmoid 输出正类概率）
    """

    def __init__(self, feature_dim: int, hidden_dim: int = 64, temperature: float = 0.7):
        super().__init__()
        self.temperature = temperature
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        logits = self.net(feat).squeeze(-1)
        return torch.sigmoid(logits / self.temperature)   # [N]


class PUClassifier(nn.Module):
    """
    完整的 PU 分类器：backbone + head。
    同时维护 RFF 模块，用于对齐惩罚计算。

    Args:
        dataset:      "cifar10" 或 "stl10"，用于选择对应 backbone
        feature_dim:  特征维度
        dropout:      Dropout 比例
        rff_dim:      RFF 映射维度
        rff_bandwidth: RBF 核带宽 σ
        rff_trainable: RFF 参数是否参与训练
    """

    def __init__(
        self,
        dataset: str = "cifar10",
        feature_dim: int = 128,
        dropout: float = 0.3,
        rff_dim: int = 512,
        rff_bandwidth: float = 1.0,
        rff_trainable: bool = False,
        temperature: float = 0.7,
    ):
        super().__init__()
        self.backbone = build_backbone(
            dataset=dataset,
            feature_dim=feature_dim,
            dropout=dropout,
        )
        self.head = ClassificationHead(feature_dim=feature_dim, temperature=temperature)
        self.rff = RandomFourierFeatures(
            input_dim=feature_dim,
            rff_dim=rff_dim,
            bandwidth=rff_bandwidth,
            trainable=rff_trainable,
        )

    def forward(self, x: torch.Tensor):
        """
        Returns:
            prob: [N]   正类概率
            feat: [N, feature_dim]  L2 归一化特征
        """
        feat = self.backbone(x)
        prob = self.head(feat)
        return prob, feat

    def get_rff_features(self, feat: torch.Tensor) -> torch.Tensor:
        return self.rff(feat)
