"""
uPU (unbiased PU) 损失函数

Reference: du Plessis et al., "Analysis of Learning from Positive and Unlabeled Data" (NeurIPS 2014)

风险估计器（有偏，可能为负）：
  R_pu(g) = π * R_p+(g) + R_u-(g) - π * R_p-(g)

注意：uPU 没有非负约束，训练后期可能过拟合导致损失为负。
nnPU 是其改进版本。
"""

import torch
import torch.nn.functional as F


def upu_loss(p_p: torch.Tensor, p_u: torch.Tensor, prior: float) -> torch.Tensor:
    """
    uPU 损失（无非负约束）。

    Args:
        p_p:   有标签正样本预测概率 [N_p]
        p_u:   无标签样本预测概率   [N_u]
        prior: 正类先验比例 π

    Returns:
        loss: 标量
    """
    r_p_pos = F.binary_cross_entropy(p_p, torch.ones_like(p_p),  reduction="mean")
    r_p_neg = F.binary_cross_entropy(p_p, torch.zeros_like(p_p), reduction="mean")
    r_u_neg = F.binary_cross_entropy(p_u, torch.zeros_like(p_u), reduction="mean")

    return prior * r_p_pos + r_u_neg - prior * r_p_neg
