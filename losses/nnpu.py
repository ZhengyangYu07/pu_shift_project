"""
nnPU（non-negative Positive-Unlabeled）损失函数

Reference: Kiryo et al., "Positive-Unlabeled Learning with Non-Negative Risk Estimator" (NeurIPS 2017)

风险估计器：
  R_pu(g) = π * R_p+(g) + max(0, R_u-(g) - π * R_p-(g))
其中：
  R_p+(g) = E_{x~p(x|y=1)}[ℓ(g(x), 1)]
  R_p-(g) = E_{x~p(x|y=1)}[ℓ(g(x), 0)]
  R_u-(g) = E_{x~p(x)}[ℓ(g(x), 0)]
  π = P(y=1)（正类先验）
"""

import torch
import torch.nn.functional as F


def binary_cross_entropy_pos(prob: torch.Tensor) -> torch.Tensor:
    """BCE 对正类标签：ℓ(g(x), 1) = -log(g(x))"""
    return F.binary_cross_entropy(prob, torch.ones_like(prob), reduction="mean")


def binary_cross_entropy_neg(prob: torch.Tensor) -> torch.Tensor:
    """BCE 对负类标签：ℓ(g(x), 0) = -log(1 - g(x))"""
    return F.binary_cross_entropy(prob, torch.zeros_like(prob), reduction="mean")


def nnpu_loss(
    p_p: torch.Tensor,
    p_u: torch.Tensor,
    prior: float,
) -> torch.Tensor:
    """
    nnPU 损失。

    Args:
        p_p:   有标签正样本的预测概率，shape [N_p]
        p_u:   无标签样本的预测概率，shape [N_u]
        prior: 正类先验比例 π

    Returns:
        loss: 标量
    """
    # R_p+(g)：正样本上的正标签损失
    r_p_pos = binary_cross_entropy_pos(p_p)

    # R_p-(g)：正样本上的负标签损失（估计无标签中正样本的贡献）
    r_p_neg = binary_cross_entropy_neg(p_p)

    # R_u-(g)：无标签样本上的负标签损失
    r_u_neg = binary_cross_entropy_neg(p_u)

    # nnPU 核心：非负约束防止过拟合
    nnpu_risk = prior * r_p_pos + torch.clamp(r_u_neg - prior * r_p_neg, min=0.0)

    return nnpu_risk


def weighted_nnpu_loss(
    p_p: torch.Tensor,
    p_u: torch.Tensor,
    prior: float,
    pos_weights: torch.Tensor,
) -> torch.Tensor:
    """
    Positive-reweighted nnPU risk.

    pos_weights corrects the biased labeled-positive distribution. The weights
    are normalized to have mean one, so the class-prior scale remains controlled.
    """
    weights = pos_weights.detach().clamp_min(0.0)
    weights = weights / (weights.mean() + 1e-8)

    bce_p_pos = F.binary_cross_entropy(
        p_p, torch.ones_like(p_p), reduction="none"
    )
    bce_p_neg = F.binary_cross_entropy(
        p_p, torch.zeros_like(p_p), reduction="none"
    )
    r_p_pos = (weights * bce_p_pos).mean()
    r_p_neg = (weights * bce_p_neg).mean()
    r_u_neg = binary_cross_entropy_neg(p_u)

    return prior * r_p_pos + torch.clamp(r_u_neg - prior * r_p_neg, min=0.0)
