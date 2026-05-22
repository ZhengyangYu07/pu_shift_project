"""
PULSE (PU Learning under covariate Shift with importance wEights) 损失函数

Reference: Garg et al., "Mixture Proportion Estimation and PU Learning: A Modern Approach" (NeurIPS 2021)
简化实现：用密度比估计（importance weighting）修正有标签正样本的分布偏移。

核心思想：
  有标签正样本 x ~ p_lab(x|y=1)，目标分布正样本 x ~ p_tgt(x|y=1)
  通过估计重要性权重 w(x) = p_tgt(x) / p_lab(x) 来修正分布偏移

简化实现（无需独立密度比估计器）：
  用当前分类器输出的置信度作为软重要性权重的代理：
  w(x) ∝ 1 / g(x) 的平滑版本，置信度低的正样本（难样本）权重更高。
  这与 self-paced curriculum 的思路相反，给"被忽视的难样本"更多权重。

  实际上等价于：在 nnPU 基础上对有标签正样本做重要性加权。
"""

import torch
import torch.nn.functional as F


def pulse_loss(
    p_p: torch.Tensor,
    p_u: torch.Tensor,
    prior: float,
    temperature: float = 2.0,
) -> torch.Tensor:
    """
    PULSE 简化版损失（重要性加权 nnPU）。

    Args:
        p_p:         有标签正样本预测概率 [N_p]
        p_u:         无标签样本预测概率   [N_u]
        prior:       正类先验比例 π
        temperature: 软化重要性权重的温度参数

    Returns:
        loss: 标量
    """
    # 重要性权重：对目标分布中难样本（低置信度）上调权重
    # w(x) = softmax(-p_p * temperature)，即置信度越低权重越高
    with torch.no_grad():
        log_w = -p_p.detach() * temperature
        weights = torch.softmax(log_w, dim=0) * len(p_p)  # 归一化使均值为1

    # 加权正样本损失
    bce_pos = F.binary_cross_entropy(p_p, torch.ones_like(p_p),  reduction="none")
    bce_neg = F.binary_cross_entropy(p_p, torch.zeros_like(p_p), reduction="none")

    r_p_pos = (weights * bce_pos).mean()
    r_p_neg = (weights * bce_neg).mean()
    r_u_neg = F.binary_cross_entropy(p_u, torch.zeros_like(p_u), reduction="mean")

    # nnPU 非负约束
    nnpu_risk = prior * r_p_pos + torch.clamp(r_u_neg - prior * r_p_neg, min=0.0)
    return nnpu_risk
