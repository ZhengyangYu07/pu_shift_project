"""
随机傅里叶特征（Random Fourier Features）近似 RBF 核
用于高效计算 MMD（最大均值差异）

理论：Bochner 定理 + Rahimi & Recht (2007)
φ(x) = sqrt(2/D) * cos(W x + b)
  W ~ N(0, σ^{-2} I)
  b ~ Uniform[0, 2π]

满足：E[φ(x)ᵀφ(y)] ≈ k(x, y) = exp(-||x-y||² / (2σ²))
"""

import math
import torch
import torch.nn as nn


class RandomFourierFeatures(nn.Module):
    """
    将输入特征 x ∈ R^d 映射到 R^D 的随机傅里叶近似空间。
    W, b 默认不参与梯度更新（固定随机投影），以保持训练稳定性。
    """

    def __init__(self, input_dim: int, rff_dim: int, bandwidth: float = 1.0, trainable: bool = False):
        """
        Args:
            input_dim:  输入特征维度 d
            rff_dim:    RFF输出维度 D（越大近似越精确，通常256~1024）
            bandwidth:  RBF核带宽 σ
            trainable:  W, b 是否可训练
        """
        super().__init__()
        self.input_dim = input_dim
        self.rff_dim = rff_dim
        self.bandwidth = bandwidth

        # W ~ N(0, σ^{-2} I)，shape [D, d]
        W_init = torch.randn(rff_dim, input_dim) / bandwidth
        # b ~ Uniform[0, 2π]，shape [D]
        b_init = torch.rand(rff_dim) * 2 * math.pi

        if trainable:
            self.W = nn.Parameter(W_init)
            self.b = nn.Parameter(b_init)
        else:
            self.register_buffer("W", W_init)
            self.register_buffer("b", b_init)

        self.scale = math.sqrt(2.0 / rff_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: shape [N, d]
        Returns:
            φ(x): shape [N, D]
        """
        # z = W x^T + b，shape [N, D]
        z = x @ self.W.t() + self.b.unsqueeze(0)  # [N, D]
        return self.scale * torch.cos(z)

    def resample(self, bandwidth: float = None):
        """
        用新带宽重采样随机投影矩阵 W 和偏置 b。
        由 alignment.py 的 curriculum_weighted_mmd_penalty 调用，
        实现自适应 RFF 带宽（median heuristic）。

        Args:
            bandwidth: 新带宽 σ；若为 None 则沿用当前 self.bandwidth
        """
        if bandwidth is not None:
            self.bandwidth = bandwidth

        device = self.W.device
        dtype  = self.W.dtype

        W_new = torch.randn(self.rff_dim, self.input_dim,
                            device=device, dtype=dtype) / self.bandwidth
        b_new = torch.rand(self.rff_dim,
                           device=device, dtype=dtype) * 2 * math.pi

        # 兼容 register_buffer 和 nn.Parameter 两种模式
        if isinstance(self.W, nn.Parameter):
            self.W.data.copy_(W_new)
            self.b.data.copy_(b_new)
        else:
            self.W.copy_(W_new)
            self.b.copy_(b_new)

    def extra_repr(self):
        return (f"input_dim={self.input_dim}, rff_dim={self.rff_dim}, "
                f"bandwidth={self.bandwidth}, trainable={isinstance(self.W, nn.Parameter)}")
