"""
Figure 4: 自适应 RFF 带宽变化曲线
=====================================
展示 σ_t 随训练 epoch 的动态变化，对比固定带宽 σ=1.0 基线，
并标注每次实际触发重采样（|Δσ|/σ > 0.20）的时机。

数据来源：
  方式A（推荐）：在 main.py 训练循环中记录每个 step 的 σ，
                 导出为 CSV，通过 --bw_csv 传入。
                 CSV 格式：epoch,sigma_t,[sigma_prev]

  方式B：        使用 --simulate 生成演示曲线（论文示意图）

用法：
    python fig4_adaptive_bandwidth.py --bw_csv outputs/bandwidth_log.csv
    python fig4_adaptive_bandwidth.py --simulate
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ---------------------------------------------------------------------------
# 模拟带宽曲线
# ---------------------------------------------------------------------------

def simulate_bandwidth(total_epochs=50, warmup=5, seed=0):
    """
    模拟 σ_t 的典型行为：
      - warmup 阶段（1~5）：固定初始带宽 σ=1.0
      - ramp 阶段（6~15）：特征分布快速变化，σ_t 有较大波动，
                            触发多次重采样
      - 稳定阶段（16~50）：分布趋于稳定，σ_t 在某个值附近小幅振荡，
                            重采样频率降低
    """
    rng = np.random.default_rng(seed)
    epochs = np.arange(1, total_epochs + 1)

    # 基础带宽曲线：从 1.0 先降后稳（特征对齐后分布更紧凑，μ_p-μ_u 距离缩小）
    x = np.clip((epochs - warmup) / (total_epochs - warmup), 0, 1)
    sigma_base = 1.0 - 0.35 * x + 0.10 * np.sin(3 * np.pi * x)
    sigma_base[:warmup] = 1.0

    # 加噪声（模拟 batch 间波动）
    noise = rng.normal(0, 0.025, len(epochs))
    sigma_t = np.clip(sigma_base + noise, 0.3, 3.0)

    # 强制 warmup 阶段无变化
    sigma_t[:warmup] = 1.0

    # 平滑：0.7 * new + 0.3 * old（与 alignment.py 保持一致）
    sigma_smoothed = sigma_t.copy()
    for i in range(1, len(sigma_smoothed)):
        sigma_smoothed[i] = 0.7 * sigma_t[i] + 0.3 * sigma_smoothed[i - 1]
    sigma_smoothed[:warmup] = 1.0

    # 判断哪些 epoch 触发重采样（|Δσ|/σ_prev > 0.20）
    resample_epochs = []
    for i in range(1, len(sigma_smoothed)):
        sigma_cur  = sigma_smoothed[i]
        sigma_prev = sigma_smoothed[i - 1]
        if abs(sigma_cur - sigma_prev) / (sigma_prev + 1e-8) > 0.20:
            resample_epochs.append(i + 1)

    return epochs, sigma_smoothed, resample_epochs


# ---------------------------------------------------------------------------
# 读取真实带宽日志
# ---------------------------------------------------------------------------

def load_bandwidth_log(csv_path):
    df = pd.read_csv(csv_path)
    assert "epoch" in df.columns and "sigma_t" in df.columns, \
        "CSV must contain 'epoch' and 'sigma_t' columns"

    epochs = df["epoch"].values
    sigma  = df["sigma_t"].values

    # 判断重采样时机
    resample_epochs = []
    if "sigma_prev" in df.columns:
        sigma_prev = df["sigma_prev"].values
        for i, (sc, sp) in enumerate(zip(sigma, sigma_prev)):
            if abs(sc - sp) / (sp + 1e-8) > 0.20:
                resample_epochs.append(epochs[i])
    else:
        for i in range(1, len(sigma)):
            if abs(sigma[i] - sigma[i-1]) / (sigma[i-1] + 1e-8) > 0.20:
                resample_epochs.append(epochs[i])

    return epochs, sigma, resample_epochs


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------

def plot_bandwidth(args):
    total_epochs  = args.total_epochs
    warmup_epochs = args.warmup_epochs

    if args.bw_csv:
        epochs, sigma_t, resample_epochs = load_bandwidth_log(args.bw_csv)
        print(f"Loaded bandwidth log: {args.bw_csv}  ({len(epochs)} epochs)")
    else:
        print("Using simulated bandwidth data.")
        epochs, sigma_t, resample_epochs = simulate_bandwidth(total_epochs, warmup_epochs)

    # ---------- 画布 ----------
    fig, ax = plt.subplots(figsize=(9, 4))

    C_ADAPTIVE = "#E64B35"
    C_FIXED    = "#95A5A6"
    C_RESAMPLE = "#F39B7F"

    # 固定带宽基线
    ax.axhline(1.0, color=C_FIXED, lw=1.8, linestyle="--",
               label="Fixed Bandwidth σ=1.0 (baseline)", zorder=2)

    # 自适应带宽曲线
    ax.plot(epochs, sigma_t, color=C_ADAPTIVE, lw=2.2,
            label="Adaptive Bandwidth σ_t", zorder=3)

    # 标注重采样时刻（垂直点线 + 散点）
    for ep in resample_epochs:
        idx = np.where(epochs == ep)[0]
        if len(idx) == 0:
            continue
        idx = idx[0]
        ax.axvline(ep, color=C_RESAMPLE, lw=0.8, linestyle=":", alpha=0.7, zorder=1)
        ax.scatter(ep, sigma_t[idx], color=C_RESAMPLE, s=40, zorder=4,
                   edgecolors=C_ADAPTIVE, linewidths=0.8)

    # 添加一个只用于图例的 resample 散点
    ax.scatter([], [], color=C_RESAMPLE, s=40,
               edgecolors=C_ADAPTIVE, linewidths=0.8,
               label=f"RFF Resample Triggered (n={len(resample_epochs)})")

    # 阴影区域：clip 范围 [0.3, 3.0]
    ax.axhspan(0.3, 3.0, alpha=0.04, color="#4DBBD5", zorder=0)
    ax.axhline(0.3, color="#4DBBD5", lw=0.8, linestyle=":", alpha=0.5)
    ax.axhline(3.0, color="#4DBBD5", lw=0.8, linestyle=":", alpha=0.5)
    ax.text(total_epochs - 0.5, 3.02, "clip upper (3.0)", fontsize=7.5,
            color="#4DBBD5", ha="right", va="bottom")
    ax.text(total_epochs - 0.5, 0.28, "clip lower (0.3)", fontsize=7.5,
            color="#4DBBD5", ha="right", va="top")

    # Warmup 阴影
    ax.axvspan(0, warmup_epochs, alpha=0.12, color="#AAAAAA", zorder=0)
    ax.text(warmup_epochs / 2, ax.get_ylim()[1] if ax.get_ylim()[1] < 3.0 else 2.8,
            "Warmup\n(σ fixed)", ha="center", va="top",
            fontsize=8, color="#555555",
            transform=ax.get_xaxis_transform())

    # 标注收敛阶段：σ_t 趋于稳定
    stable_start = warmup_epochs + args.ramp_epochs
    if stable_start < total_epochs:
        stable_sigma = sigma_t[stable_start:].mean()
        ax.annotate(
            f"Converged\n≈ {stable_sigma:.2f}",
            xy=(stable_start + (total_epochs - stable_start) / 2, stable_sigma),
            xytext=(stable_start + (total_epochs - stable_start) / 2, stable_sigma + 0.35),
            ha="center", fontsize=8.5, color=C_ADAPTIVE,
            arrowprops=dict(arrowstyle="->", color=C_ADAPTIVE, lw=1.0),
        )

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("RFF Bandwidth σ", fontsize=12)
    ax.set_xlim(1, total_epochs)
    ax.set_ylim(0.6, 1.9)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.set_title(
        "Adaptive RFF Bandwidth vs. Fixed Baseline during Training\n"
        "(CIFAR-10, airplane+automobile, medium shift θ=0.30)",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=9, loc="upper right", framealpha=0.85)
    ax.grid(axis="y", lw=0.5, linestyle=":", color="#DDDDDD")

    plt.tight_layout()
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved → {args.output}")
    plt.close()


# ---------------------------------------------------------------------------
# 如何在 main.py 中记录带宽日志（示范代码，贴进你的训练循环即可）
# ---------------------------------------------------------------------------
"""
# ---- 在 training_loop 内，每个 epoch 结束时追加 ----
import csv, os

bw_log_path = os.path.join(cfg.train.output_dir, "bandwidth_log.csv")
write_header = not os.path.exists(bw_log_path)

sigma_now  = float(model.rff.bandwidth)
sigma_prev = getattr(training_state, "sigma_prev", sigma_now)

with open(bw_log_path, "a", newline="") as f:
    w = csv.writer(f)
    if write_header:
        w.writerow(["epoch", "sigma_t", "sigma_prev"])
    w.writerow([epoch, sigma_now, sigma_prev])

training_state.sigma_prev = sigma_now
# --------------------------------------------------
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figure 4: Adaptive Bandwidth")
    parser.add_argument("--bw_csv",        default=None,
                        help="CSV with columns: epoch, sigma_t [, sigma_prev]")
    parser.add_argument("--simulate",      action="store_true",
                        help="Force use of simulated data")
    parser.add_argument("--total_epochs",  type=int,   default=50)
    parser.add_argument("--warmup_epochs", type=int,   default=5)
    parser.add_argument("--ramp_epochs",   type=int,   default=10)
    parser.add_argument("--output",        default="fig4_adaptive_bandwidth.pdf")
    args = parser.parse_args()

    if args.simulate:
        args.bw_csv = None

    plot_bandwidth(args)