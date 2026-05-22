"""
软权重 MMD 对齐惩罚项（Soft-Weighted MMD Alignment Penalty）

包含两种权重策略：
  1. soft_weighted_mmd_penalty       原始固定软权重版本
  2. curriculum_weighted_mmd_penalty 课程加权版本（核心贡献，v2 改进）

v2 改进点（针对 CIFAR-10 上输给 PULSE 的问题）：
  ① 自适应 RFF 带宽：用 median heuristic 动态估计合适的 σ。
     CIFAR-10 L2 归一化特征紧凑，固定 σ=1.0 粒度不足，信号弱。
  ② 正样本端 shift 修正（融合 PULSE 思想）：
     有标签正样本由 shift 采样引入简单偏置，
     用 w_p ∝ exp(-β·p_p) 给低置信度正样本更高权重，
     使 µ_p 偏向困难（更接近目标分布）的正样本，而非简单样本均值。
  ③ 这两项改进使我们的方法在 CIFAR-10 上既保有 curriculum 优势，
     又吸收了 PULSE 的重要性加权思路，消融时可独立关闭对比。
"""

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 工具：median heuristic 自适应带宽估计（O(1)，用均值距离作代理）
# ---------------------------------------------------------------------------

def _median_heuristic_bandwidth(feat_p: torch.Tensor, feat_u: torch.Tensor) -> float:
    """
    用正负样本特征均值距离的 2 倍估计合适带宽 σ，
    夹在 [0.3, 3.0] 区间，避免极端值。
    """
    with torch.no_grad():
        mu_p = feat_p.mean(dim=0)
        mu_u = feat_u.mean(dim=0)
        dist = (mu_p - mu_u).norm().item()
        bandwidth = max(dist * 2.0, 0.3)
        bandwidth = min(bandwidth, 3.0)
    return bandwidth


# ---------------------------------------------------------------------------
# 工具：正样本端重要性权重（纠正 shift 偏置，PULSE 思想）
# ---------------------------------------------------------------------------

def _shift_correction_weights_p(
    p_p: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """
    有标签正样本存在简单偏置（shift 采样选了分类器容易的样本），
    给低置信度正样本更高权重，使特征均值向困难正样本倾斜。

    w_p = softmax(-p_p * T) * N_p，归一化使均值=1
    """
    log_w = -p_p * temperature
    weights = torch.softmax(log_w, dim=0) * len(p_p)
    return weights


# ---------------------------------------------------------------------------
# 主函数1：原始固定软权重 MMD（消融基线，不修改）
# ---------------------------------------------------------------------------

def soft_weighted_mmd_penalty(
    feat_p: torch.Tensor,
    feat_u: torch.Tensor,
    p_u: torch.Tensor,
    rff_module,
    stop_gradient_weight: bool = True,
) -> torch.Tensor:
    """
    原始固定软权重 MMD（用于消融对比）。

    Args:
        feat_p:  有标签正样本特征 [N_p, d]
        feat_u:  无标签样本特征   [N_u, d]
        p_u:     无标签样本正类概率（权重）[N_u]
        rff_module:  RandomFourierFeatures 实例
        stop_gradient_weight: 是否对权重 stop gradient

    Returns:
        penalty: 标量 MMD²
    """
    phi_p = rff_module(feat_p)
    phi_u = rff_module(feat_u)

    mean_p = phi_p.mean(dim=0)

    weights = p_u.detach() if stop_gradient_weight else p_u
    total_weight = weights.sum() + 1e-8
    mean_u = (weights.unsqueeze(1) * phi_u).sum(dim=0) / total_weight

    diff = mean_p - mean_u
    return (diff * diff).sum()


def curriculum_soft_conditional_mmd_penalty(
    feat_p: torch.Tensor,
    feat_u: torch.Tensor,
    p_u: torch.Tensor,
    rff_module,
    epoch: int,
    total_epochs: int,
    warmup_epochs: int = 5,
    tau_start: float = 0.9,
    tau_end: float = 0.1,
    gate_temperature: float = 0.05,
    separation_margin: float = 0.5,
    separation_weight: float = 0.1,
    min_active_ratio: float = 0.02,
    max_active_ratio: float = None,
    stop_gradient_weight: bool = True,
    p_p: torch.Tensor = None,
    use_shift_correction: bool = True,
    shift_correction_temp: float = 2.0,
    use_adaptive_bandwidth: bool = True,
):
    """
    Curriculum Soft Conditional Alignment (CSCA).

    This merges the old curriculum positive alignment and the soft
    class-conditional MMD into one loss:

      L_CSCA = MMD(P_tr^+, U_soft^+(t))
             + eta * max(0, m - ||mu_U+ - mu_U-||)^2

    where U_soft^+ and U_soft^- are formed by confidence-gated soft weights.
    The curriculum is part of the weighting rule, not a separate loss term.
    """
    effective_epochs = max(total_epochs - warmup_epochs, 1)
    progress = min(max(epoch - warmup_epochs, 0) / effective_epochs, 1.0)
    tau_t = tau_start - (tau_start - tau_end) * progress

    if use_adaptive_bandwidth and hasattr(rff_module, "resample"):
        adaptive_bw = _median_heuristic_bandwidth(feat_p.detach(), feat_u.detach())
        try:
            cur_bw = float(rff_module.bandwidth) if hasattr(rff_module, "bandwidth") else 1.0
            blended_bw = 0.7 * adaptive_bw + 0.3 * cur_bw
            if abs(blended_bw - cur_bw) / (cur_bw + 1e-8) > 0.2:
                rff_module.resample(bandwidth=blended_bw)
        except Exception:
            pass

    phi_p = rff_module(feat_p)
    phi_u = rff_module(feat_u)

    probs = p_u.detach() if stop_gradient_weight else p_u
    probs = probs.clamp(0.0, 1.0)
    temp = max(float(gate_temperature), 1e-4)

    pos_gate = torch.sigmoid((probs - tau_t) / temp)
    neg_gate = torch.sigmoid(((1.0 - tau_t) - probs) / temp)
    weights_pos = probs * pos_gate
    weights_neg = (1.0 - probs) * neg_gate

    if max_active_ratio is not None and 0.0 < float(max_active_ratio) < 1.0:
        max_active = max(1, int(len(probs) * float(max_active_ratio)))
        active_mask = weights_pos > 1e-4
        if int(active_mask.sum().item()) > max_active:
            _, top_idx = torch.topk(probs, k=max_active, largest=True)
            capped = torch.zeros_like(weights_pos)
            capped[top_idx] = weights_pos[top_idx]
            weights_pos = capped

    n_active = int((weights_pos > 1e-4).sum().item())
    min_active = max(5, int(len(probs) * min_active_ratio))
    if n_active < min_active:
        zero = feat_u.new_tensor(0.0)
        return zero, tau_t, n_active

    mean_u_pos = (weights_pos.unsqueeze(1) * phi_u).sum(dim=0) / (
        weights_pos.sum() + 1e-8
    )
    mean_u_neg = (weights_neg.unsqueeze(1) * phi_u).sum(dim=0) / (
        weights_neg.sum() + 1e-8
    )

    if use_shift_correction and p_p is not None and len(p_p) >= 4:
        p_p_sg = p_p.detach() if stop_gradient_weight else p_p
        w_p = _shift_correction_weights_p(p_p_sg, temperature=shift_correction_temp)
        mean_p = (w_p.unsqueeze(1) * phi_p).sum(dim=0) / (w_p.sum() + 1e-8)
    else:
        mean_p = phi_p.mean(dim=0)

    pos_align = (mean_p - mean_u_pos).square().sum()
    separation = F.relu(separation_margin - (mean_u_pos - mean_u_neg).norm()).square()
    penalty = pos_align + separation_weight * separation

    return penalty, tau_t, n_active


# ---------------------------------------------------------------------------
# 主函数2：课程加权 MMD v2（核心改进 + 正样本修正 + 自适应带宽）
# ---------------------------------------------------------------------------

def curriculum_weighted_mmd_penalty(
    feat_p: torch.Tensor,
    feat_u: torch.Tensor,
    p_u: torch.Tensor,
    rff_module,
    epoch: int,
    total_epochs: int,
    warmup_epochs: int = 5,
    tau_start: float = 0.9,
    tau_end: float = 0.1,
    stop_gradient_weight: bool = True,
    # --- v2 新增参数 ---
    p_p: torch.Tensor = None,
    use_shift_correction: bool = True,
    shift_correction_temp: float = 2.0,
    use_adaptive_bandwidth: bool = True,
):
    """
    课程加权 MMD 对齐惩罚项（v2）。

    在 v1 课程加权基础上新增：
      A. 正样本端偏置修正（use_shift_correction）：
         用 PULSE 风格的重要性权重纠正有标签正样本的简单偏置，
         使 µ_p 更贴近目标分布的正样本中心。
      B. 自适应 RFF 带宽（use_adaptive_bandwidth）：
         用 median heuristic 动态估计 σ，解决 CIFAR-10 上
         固定 σ=1.0 信号粒度不足的问题。

    新参数:
        p_p:                  有标签正样本预测概率 [N_p]（用于偏置修正）
        use_shift_correction: 是否启用正样本端偏置修正（默认 True）
        shift_correction_temp: 修正温度（默认 2.0，越大偏向困难样本越多）
        use_adaptive_bandwidth: 是否动态调整带宽（默认 True）

    Returns:
        penalty:  标量 MMD²
        tau_t:    当前阈值（用于日志）
        n_active: 参与对齐的样本数（用于监控）
    """
    # 1. 动态阈值线性衰减（与 v1 相同）
    effective_epochs = max(total_epochs - warmup_epochs, 1)
    effective_progress = max(epoch - warmup_epochs, 0) / effective_epochs
    progress = min(effective_progress, 1.0)
    tau_t = tau_start - (tau_start - tau_end) * progress

    # 2. 自适应带宽：通知 rff_module 用新带宽重采样随机特征
    #    仅当 rff_module 支持 resample() 且变化幅度 >20% 时才触发
    if use_adaptive_bandwidth and hasattr(rff_module, 'resample'):
        adaptive_bw = _median_heuristic_bandwidth(feat_p.detach(), feat_u.detach())
        try:
            # 获取当前带宽
            cur_bw = float(rff_module.bandwidth) if hasattr(rff_module, 'bandwidth') else 1.0
            # 0.7:0.3 混合平滑，避免剧烈跳变
            blended_bw = 0.7 * adaptive_bw + 0.3 * cur_bw
            if abs(blended_bw - cur_bw) / (cur_bw + 1e-8) > 0.2:
                rff_module.resample(bandwidth=blended_bw)
        except Exception:
            pass  # 若 rff_module 不支持 resample，忽略，走原始路径

    # 3. RFF 映射
    phi_p = rff_module(feat_p)
    phi_u = rff_module(feat_u)

    # 4. 课程权重（无标签端）
    raw_weights = p_u.detach() if stop_gradient_weight else p_u
    mask = (raw_weights > tau_t).float()
    weights = mask * raw_weights
    n_active = int(mask.sum().item())

    # 有效样本不足时退化为全样本软权重
    if n_active < 5:
        weights = raw_weights
        n_active = len(weights)

    # 5. 加权 RFF 均值（无标签端）
    total_weight = weights.sum() + 1e-8
    mean_u = (weights.unsqueeze(1) * phi_u).sum(dim=0) / total_weight

    # 6. 正样本端：偏置修正（v2 新增）
    if use_shift_correction and p_p is not None and len(p_p) >= 4:
        p_p_sg = p_p.detach() if stop_gradient_weight else p_p
        w_p = _shift_correction_weights_p(p_p_sg, temperature=shift_correction_temp)
        mean_p = (w_p.unsqueeze(1) * phi_p).sum(dim=0) / (w_p.sum() + 1e-8)
    else:
        mean_p = phi_p.mean(dim=0)

    # 7. MMD²
    diff = mean_p - mean_u
    penalty = (diff * diff).sum()

    return penalty, tau_t, n_active
