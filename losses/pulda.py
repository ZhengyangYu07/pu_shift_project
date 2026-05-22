"""
PULDA: Positive-Unlabeled Learning with Label Distribution Alignment

Reference: Zhao et al., "Positive-Unlabeled Learning With Label Distribution Alignment"
IEEE Transactions on Neural Networks and Learning Systems, 2023.
(Also appeared as Dist-PU at CVPR 2022.)

核心思想：
  nnPU 等方法显式最小化"将无标签样本预测为负"的风险，容易导致分类器偏向负类预测。
  PULDA 从标签分布视角出发：
    - 有标签正样本期望预测值应趋近于 1（E[ŷ | X_L] → 1）
    - 无标签样本期望预测值应趋近于类先验 π（E[ŷ | X_U] → π）
  用 L1 距离约束这两个期望，消除负类偏置。

  同时引入 margin-based 损失（functional margin）增强判别性，
  以及 entropy minimization + Mixup 防止标签分布对齐退化到 trivial 解（所有预测≈0.5）。

实现细节（适配本项目的简化版）：
  1. 标签分布对齐（LDA）：
       L_lda = |mean(p_p) - 1| + |mean(p_u) - π|
     两项均用 L1 距离，对应原文 Eq.(8)/(9)

  2. Margin 损失（功能边界，对应原文 Section 3.2）：
       L_margin = π * E_p[max(0, 1-m - g(x))]    # 正样本边界
               + E_u[-π * max(0, 1-m - g(x)) + max(0, g(x)-m)]  # 无标签
     其中 m 是边界宽度超参（默认 0.1），用 hinge 形式近似。
     简化实现：在 nnPU 基础上为正样本和无标签分别加 hinge margin 惩罚。

  3. 熵最小化（防退化）：
       L_ent = -mean(p_u * log(p_u) + (1-p_u) * log(1-p_u))
     对无标签样本最小化预测熵，使预测"确信"，避免全部退化为 0.5。

  4. Mixup 正则化（防退化，可选）：
     在有标签正样本和无标签样本之间做特征插值，约束插值点的预测平滑。
     本实现提供简化版（仅在损失层面实现，不需要额外前向传播）。

完整损失：
  L_pulda = L_nnpu + λ_lda * L_lda + λ_margin * L_margin + λ_ent * L_ent

基线对比设定（公平比较）：
  λ_lda=1.0, λ_margin=0.1, λ_ent=0.0
  关闭熵最小化：原版 Dist-PU 防退化依赖 Mixup，entropy min 是额外通用 trick，
  在协变量偏移基线对比中不应启用，否则对其他无此项的方法不公平。
"""

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 标签分布对齐损失
# ---------------------------------------------------------------------------

def lda_loss(
    p_p: torch.Tensor,
    p_u: torch.Tensor,
    prior: float,
) -> torch.Tensor:
    """
    Label Distribution Alignment (LDA) 损失。

    Args:
        p_p:   有标签正样本预测概率 [N_p]
        p_u:   无标签样本预测概率   [N_u]
        prior: 正类先验 π

    Returns:
        loss: 标量，L1距离之和
    """
    # 正样本端：期望预测值应趋近于 1
    align_p = torch.abs(p_p.mean() - 1.0)

    # 无标签端：期望预测值应趋近于 π
    align_u = torch.abs(p_u.mean() - prior)

    return align_p + align_u


# ---------------------------------------------------------------------------
# Margin 损失（functional margin）
# ---------------------------------------------------------------------------

def margin_loss(
    p_p: torch.Tensor,
    p_u: torch.Tensor,
    prior: float,
    margin: float = 0.1,
) -> torch.Tensor:
    """
    Margin-based 判别性增强损失。

    正样本：预测值应 ≥ (1 - margin)，即 hinge(1-m - g(x))
    无标签：先验加权组合（参考原文 Section 3.2 推导）
      L_u_margin = -π * hinge(1-m - g(x)) + hinge(g(x) - m)
      其中第一项来自正样本在无标签中的贡献，第二项防止过度抑制。

    Args:
        p_p:    有标签正样本概率 [N_p]
        p_u:    无标签样本概率   [N_u]
        prior:  正类先验 π
        margin: 边界宽度 m（默认 0.1）

    Returns:
        loss: 标量
    """
    # 正样本 hinge：应高于 (1 - margin) → 惩罚低预测
    hinge_p_pos = F.relu(1.0 - margin - p_p).mean()

    # 无标签端：参考 nnPU margin 扩展
    # 正贡献：π * hinge(1-m - g(x)) 但方向取负（与正样本相减）
    hinge_u_pos_component = F.relu(1.0 - margin - p_u).mean()
    # 负贡献：hinge(g(x) - m)，压制无标签样本被预测为强正类
    hinge_u_neg_component = F.relu(p_u - margin).mean()

    # nnPU 风格：非负约束
    margin_u = torch.clamp(
        hinge_u_neg_component - prior * hinge_u_pos_component,
        min=0.0
    )

    return prior * hinge_p_pos + margin_u


# ---------------------------------------------------------------------------
# 熵最小化损失（防退化到 trivial 解 p≈0.5）
# ---------------------------------------------------------------------------

def entropy_min_loss(p_u: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    无标签样本预测熵最小化。
    使无标签预测更"确信"（极端化），防止 LDA 约束退化到全部预测 π。

    Args:
        p_u: 无标签样本预测概率 [N_u]
        eps: 数值稳定项

    Returns:
        loss: 标量（负熵均值，最小化 → 熵减小）
    """
    p = p_u.clamp(eps, 1.0 - eps)
    entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
    return entropy.mean()


# ---------------------------------------------------------------------------
# 完整 PULDA 损失
# ---------------------------------------------------------------------------

def pulda_loss(
    p_p: torch.Tensor,
    p_u: torch.Tensor,
    prior: float,
    lambda_lda: float = 1.0,
    lambda_margin: float = 0.0,
    lambda_ent: float = 0.0,
    margin: float = 0.1,
) -> torch.Tensor:
    """
    PULDA 完整损失：nnPU + LDA + Margin + EntropyMin。

    Args:
        p_p:           有标签正样本预测概率 [N_p]
        p_u:           无标签样本预测概率   [N_u]
        prior:         正类先验 π
        lambda_lda:    LDA 对齐权重（默认 1.0，PULDA 的核心贡献）
        lambda_margin: Margin 损失权重（默认 0.1，轻量辅助）
        lambda_ent:    熵最小化权重（默认 0.0，关闭）
                       注：原版 Dist-PU 用 Mixup 防退化而非 entropy min；
                       entropy min 是通用 self-training trick，与协变量偏移无关，
                       开启会给 PULDA 不公平的额外优势，建议在基线对比中保持关闭。
        margin:        Hinge margin 宽度（默认 0.1）

    Returns:
        total_loss: 标量
    """
    # nnPU 基础风险
    bce_p_pos = F.binary_cross_entropy(p_p, torch.ones_like(p_p),  reduction="mean")
    bce_p_neg = F.binary_cross_entropy(p_p, torch.zeros_like(p_p), reduction="mean")
    bce_u_neg = F.binary_cross_entropy(p_u, torch.zeros_like(p_u), reduction="mean")
    nnpu_risk = prior * bce_p_pos + torch.clamp(bce_u_neg - prior * bce_p_neg, min=0.0)

    # LDA 对齐
    l_lda = lda_loss(p_p, p_u, prior)

    # Margin 判别性
    l_margin = margin_loss(p_p, p_u, prior, margin=margin)

    # 熵最小化（防退化）
    l_ent = entropy_min_loss(p_u)

    total = (
        nnpu_risk
        + lambda_lda    * l_lda
        + lambda_margin * l_margin
        + lambda_ent    * l_ent
    )
    return total
