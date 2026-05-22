"""
PUc (PU learning under Covariate shift) 损失函数

Reference: Sakai & Shimizu, AAAI 2019
"Covariate Shift Adaptation on Learning from Positive and Unlabeled Data"

核心思想：
  用重要性权重 w(x) = p_te(x) / p_tr(x) 修正有标签正样本的分布偏移。
  将 nnPU 的正样本损失项乘以重要性权重，使其无偏于目标分布。

  R_PUc(g) = π * E_{p_tr(x|y=1)}[ℓ_e(g(x)) * w(x)]
            + E_{p_tr(x)}[ℓ(−g(x)) * w(x)]

重要性权重估计（简化版）：
  用一个神经网络判别器 D 区分：
    正类：有标签正样本（来自训练分布 p_tr(x|y=1)）
    负类：无标签样本（来自目标分布 p_te(x)）
  w(x) ≈ D(x) / (1 - D(x))，即 log-odds 变换

  实践中为稳定性对权重做截断：w(x) = clip(w(x), 0.1, 10.0)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImportanceWeightEstimator(nn.Module):
    """
    轻量级密度比估计器。
    输入特征 x，输出 w(x) = p_te(x) / p_tr(x) 的近似值。
    """

    def __init__(self, feature_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.w_min = 0.1
        self.w_max = 10.0

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat: 特征向量 [N, d]
        Returns:
            weights: 重要性权重 [N]，已截断
        """
        d = self.net(feat).squeeze(-1)         # [N]，判别概率
        d = d.clamp(1e-4, 1 - 1e-4)           # 数值稳定
        w = d / (1.0 - d)                       # log-odds → 密度比
        w = w.clamp(self.w_min, self.w_max)     # 截断防止极端值
        return w


def puc_loss(
    p_p: torch.Tensor,
    feat_p: torch.Tensor,
    p_u: torch.Tensor,
    feat_u: torch.Tensor,
    prior: float,
    iw_estimator: ImportanceWeightEstimator,
) -> torch.Tensor:
    """
    PUc 损失（重要性加权 nnPU）。

    Args:
        p_p:           有标签正样本预测概率 [N_p]
        feat_p:        有标签正样本特征    [N_p, d]
        p_u:           无标签样本预测概率  [N_u]
        feat_u:        无标签样本特征      [N_u, d]
        prior:         正类先验 π
        iw_estimator:  重要性权重估计器

    Returns:
        loss: 标量
    """
    # 估计重要性权重
    w_p = iw_estimator(feat_p.detach())   # [N_p]
    w_u = iw_estimator(feat_u.detach())   # [N_u]

    # 加权 BCE
    bce_p_pos = F.binary_cross_entropy(p_p, torch.ones_like(p_p),  reduction="none")
    bce_p_neg = F.binary_cross_entropy(p_p, torch.zeros_like(p_p), reduction="none")
    bce_u_neg = F.binary_cross_entropy(p_u, torch.zeros_like(p_u), reduction="none")

    # 加权风险估计
    r_p_pos = (w_p * bce_p_pos).mean()
    r_p_neg = (w_p * bce_p_neg).mean()
    r_u_neg = (w_u * bce_u_neg).mean()

    # nnPU 非负约束
    loss = prior * r_p_pos + torch.clamp(r_u_neg - prior * r_p_neg, min=0.0)
    return loss


def iw_estimator_loss(
    feat_p: torch.Tensor,
    feat_u: torch.Tensor,
    iw_estimator: ImportanceWeightEstimator,
) -> torch.Tensor:
    """
    训练重要性权重估计器的二分类损失。
    正类标签=1（有标签正样本，来自训练分布）
    负类标签=0（无标签样本，来自目标分布）
    """
    d_p = iw_estimator.net(feat_p.detach()).squeeze(-1)
    d_u = iw_estimator.net(feat_u.detach()).squeeze(-1)

    loss_p = F.binary_cross_entropy(d_p, torch.ones_like(d_p))
    loss_u = F.binary_cross_entropy(d_u, torch.zeros_like(d_u))
    return (loss_p + loss_u) / 2
