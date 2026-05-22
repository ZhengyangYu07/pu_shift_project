"""
协变量偏移可视化（论文正文图）
生成两张图，合并为一个 Figure 输出：

  Fig A（左）：有标签正样本 vs 全体正样本 的方差分布直方图对比
               三档偏移强度叠放，展示 θ 对分布截断的影响

  Fig B（右）：简单度评分（方差倒数）的 CDF 曲线
               标注 θ=0.10/0.30/0.50 三条截断线，对应 Heavy/Medium/Light

用法：
  python visualize_shift.py                        # 使用默认配置
  python visualize_shift.py --data_root ./data --seed 42 --out figures/shift_analysis.pdf

输出文件（同时保存 PDF + PNG 高分辨率版本）：
  figures/shift_analysis.pdf
  figures/shift_analysis.png
"""

import argparse
import os
import sys
import logging

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import torch
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(__file__))

# ---------------------------------------------------------------------------
# 绘图全局样式（学术风格，适合 IEEE/Springer 双栏）
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family":        "DejaVu Serif",
    "font.size":          9,
    "axes.titlesize":     10,
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "legend.fontsize":    8,
    "figure.dpi":         150,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.linewidth":     0.5,
    "lines.linewidth":    1.2,
    "patch.linewidth":    0.8,
})

# 颜色方案（色盲友好）
C_ALL   = "#2166ac"   # 全体正样本 - 蓝
C_HEAVY = "#d73027"   # θ=0.10  Heavy - 红
C_MED   = "#f46d43"   # θ=0.30  Medium - 橙
C_LIGHT = "#fdae61"   # θ=0.50  Light - 黄橙

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def compute_per_image_variance(dataset, indices: np.ndarray,
                                transform=None) -> np.ndarray:
    """
    计算指定样本的逐图像方差（均值跨通道和空间维度）。
    返回 shape [N] 的方差数组。
    """
    if transform is None:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2470, 0.2435, 0.2616],
            ),
        ])
    variances = np.zeros(len(indices))
    for i, idx in enumerate(indices):
        img, _ = dataset[int(idx)]
        if not isinstance(img, torch.Tensor):
            img = transform(img)
        # 方差：跨通道和空间取均值
        variances[i] = img.numpy().var(axis=(1, 2)).mean()
        if i % 2000 == 0 and i > 0:
            logger.info(f"  computed {i}/{len(indices)} ...")
    return variances


def get_labeled_indices(pos_global: np.ndarray,
                        variances_pos: np.ndarray,
                        threshold: float,
                        num_labeled: int,
                        seed: int) -> np.ndarray:
    """
    按分位数截断取 top-threshold% 简单样本，再随机采 num_labeled 个。
    与 dataset.py 中的 PUDataset 逻辑完全一致。
    """
    scores = 1.0 / (variances_pos + 1e-6)
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

    cutoff = np.quantile(scores, 1.0 - threshold)
    eligible_mask = scores >= cutoff
    eligible_pool = pos_global[eligible_mask]

    rng = np.random.RandomState(seed)
    n = min(num_labeled, len(eligible_pool))
    return rng.choice(eligible_pool, size=n, replace=False)


# ---------------------------------------------------------------------------
# 主绘图函数
# ---------------------------------------------------------------------------

def plot_shift_analysis(
    data_root: str,
    positive_classes: list,
    num_labeled: int,
    thresholds: dict,        # {"Heavy": 0.10, "Medium": 0.30, "Light": 0.50}
    seed: int,
    out_path: str,
    dataset_name: str = "cifar10",
):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # ---------- 加载数据集 ----------
    logger.info("Loading dataset...")
    if dataset_name == "stl10":
        raw = datasets.STL10(root=data_root, split="train", download=True)
        raw.targets = list(raw.labels)
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4467, 0.4398, 0.4066],
                std=[0.2603, 0.2566, 0.2713],
            ),
        ])
    else:
        raw = datasets.CIFAR10(root=data_root, train=True, download=True)
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2470, 0.2435, 0.2616],
            ),
        ])

    all_targets = np.array(raw.targets)

    # 划分 PU train pool（前 500/2000 为 val，余下为训练池，与 dataset.py 一致）
    rng_split = np.random.RandomState(seed)
    shuffled = rng_split.permutation(len(raw))
    val_size = 500 if dataset_name == "stl10" else 2000
    pu_train_indices = shuffled[val_size:]

    # 全体正样本（在训练池内）
    pu_targets = all_targets[pu_train_indices]
    pos_local  = np.where(np.isin(pu_targets, positive_classes))[0]
    pos_global = pu_train_indices[pos_local]

    logger.info(f"Total positive samples in PU pool: {len(pos_global)}")

    # ---------- 计算方差 ----------
    logger.info("Computing per-image variance for all positives...")
    variances_all = compute_per_image_variance(raw, pos_global, transform=tf)

    # ---------- 布局：1行2列 ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.16, top=0.90, wspace=0.36)

    class_label = "+".join(
        ["airplane", "automobile", "bird", "cat", "deer",
         "dog", "frog", "horse", "ship", "truck"][c]
        for c in positive_classes
    ) if dataset_name == "cifar10" else f"class {positive_classes}"

    fig.suptitle(
        f"Covariate shift simulation — {dataset_name.upper()} positive class: {class_label}",
        fontsize=9, y=0.98,
    )

    # ====================================================================
    # 子图 A：方差分布直方图对比
    # ====================================================================
    ax = axes[0]
    bins = np.linspace(variances_all.min(), variances_all.max(), 45)

    # 全体正样本分布
    ax.hist(variances_all, bins=bins, density=True,
            color=C_ALL, alpha=0.35, label="All positives $p(x|y{=}1)$",
            edgecolor="none")
    ax.hist(variances_all, bins=bins, density=True,
            color=C_ALL, alpha=0.0, histtype="step",
            edgecolor=C_ALL, linewidth=1.0)

    # 每档偏移的有标签正样本分布
    colors    = [C_HEAVY, C_MED, C_LIGHT]
    hatches   = ["///", "\\\\\\", "..."]
    var_label_map = {}

    for (name, theta), color, hatch in zip(thresholds.items(), colors, hatches):
        labeled_idx = get_labeled_indices(
            pos_global, variances_all, theta, num_labeled, seed
        )
        # 取出对应方差值：labeled_idx 是全局索引，需要找到在 pos_global 中的位置
        mask = np.isin(pos_global, labeled_idx)
        var_labeled = variances_all[mask]
        var_label_map[name] = var_labeled

        ax.hist(var_labeled, bins=bins, density=True,
                color=color, alpha=0.55, hatch=hatch,
                label=f"Labeled pos $\\theta$={theta} ({name})",
                edgecolor=color, linewidth=0.4)

        # 竖线标注截断点（最大方差）
        cutoff_var = var_labeled.max()
        ax.axvline(cutoff_var, color=color, linewidth=0.9,
                   linestyle="--", alpha=0.8)

    ax.set_xlabel("Per-image variance (proxy for visual complexity)")
    ax.set_ylabel("Density")
    ax.set_title("(a) Variance distribution: labeled vs. all positives")
    ax.legend(loc="upper right", framealpha=0.85, fontsize=7.5,
              handlelength=1.5, borderpad=0.5)

    # 统计注释
    for (name, theta), color in zip(thresholds.items(), colors):
        var_l = var_label_map[name]
        ax.annotate(
            f"$\\mu$={var_l.mean():.3f}",
            xy=(var_l.mean(), 0),
            xytext=(var_l.mean(), ax.get_ylim()[1] * 0.05 if ax.get_ylim()[1] > 0 else 0.5),
            fontsize=7, color=color, ha="center",
        )

    # ====================================================================
    # 子图 B：简单度评分 CDF + θ 截断线
    # ====================================================================
    ax2 = axes[1]

    # 计算简单度评分（方差倒数，归一化）
    scores_all = 1.0 / (variances_all + 1e-6)
    scores_all = (scores_all - scores_all.min()) / (scores_all.max() - scores_all.min() + 1e-8)

    # CDF（全体正样本）
    sorted_scores = np.sort(scores_all)
    cdf = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
    ax2.plot(sorted_scores, cdf, color=C_ALL, linewidth=1.4,
             label="All positives CDF")

    # θ 截断线
    for (name, theta), color in zip(thresholds.items(), colors):
        # 截断点在 score 轴上对应的值 = quantile(1-theta)
        cutoff_score = np.quantile(scores_all, 1.0 - theta)
        ax2.axvline(cutoff_score, color=color, linewidth=1.0, linestyle="--", alpha=0.9)
        ax2.axhline(1.0 - theta, color=color, linewidth=0.6, linestyle=":", alpha=0.6)

        # 标注箭头 + 文字
        ax2.annotate(
            f"$\\theta$={theta}\n({name})",
            xy=(cutoff_score, 1.0 - theta),
            xytext=(cutoff_score + 0.04, 1.0 - theta - 0.08),
            fontsize=7, color=color,
            arrowprops=dict(arrowstyle="->", color=color,
                            lw=0.7, connectionstyle="arc3,rad=0.1"),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor=color, alpha=0.85, linewidth=0.5),
        )

        # 高亮候选区域（score > cutoff）
        ax2.fill_betweenx([0, 1.0], cutoff_score, 1.0,
                          color=color, alpha=0.04)

    ax2.set_xlabel("Simplicity score  $s(x) = 1/(\\mathrm{Var}(x)+\\epsilon)$  [normalized]")
    ax2.set_ylabel("Cumulative fraction of positives")
    ax2.set_title("(b) Simplicity score CDF & selection thresholds $\\theta$")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.05)

    # 图例
    legend_elements = [
        Line2D([0], [0], color=C_ALL, lw=1.4, label="All positives CDF"),
        mpatches.Patch(facecolor=C_HEAVY, alpha=0.5, label="θ=0.10 Heavy"),
        mpatches.Patch(facecolor=C_MED,   alpha=0.5, label="θ=0.30 Medium"),
        mpatches.Patch(facecolor=C_LIGHT, alpha=0.5, label="θ=0.50 Light"),
    ]
    ax2.legend(handles=legend_elements, loc="lower right",
               framealpha=0.85, fontsize=7.5, handlelength=1.4, borderpad=0.5)

    # ====================================================================
    # 保存
    # ====================================================================
    pdf_path = out_path if out_path.endswith(".pdf") else out_path + ".pdf"
    png_path = pdf_path.replace(".pdf", ".png")

    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)

    logger.info(f"Saved: {pdf_path}")
    logger.info(f"Saved: {png_path}")

    # ---------- 打印统计摘要 ----------
    print("\n" + "=" * 55)
    print("  Shift simulation statistics")
    print("=" * 55)
    print(f"  All positives  | N={len(variances_all):5d} | "
          f"var mean={variances_all.mean():.4f} ± {variances_all.std():.4f}")
    for (name, theta), color in zip(thresholds.items(), colors):
        var_l = var_label_map[name]
        ks_stat = _ks_distance(variances_all, var_l)
        print(f"  {name:<8} θ={theta} | N={len(var_l):5d} | "
              f"var mean={var_l.mean():.4f} ± {var_l.std():.4f} | "
              f"KS-dist={ks_stat:.4f}")
    print("=" * 55)
    print("  KS-dist: Kolmogorov-Smirnov distance (0=identical, 1=max)")
    print()


def _ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """双样本 KS 距离（衡量分布偏移幅度，用于论文中的量化报告）。"""
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    combined = np.sort(np.concatenate([a_sorted, b_sorted]))
    cdf_a = np.searchsorted(a_sorted, combined, side="right") / len(a_sorted)
    cdf_b = np.searchsorted(b_sorted, combined, side="right") / len(b_sorted)
    return float(np.max(np.abs(cdf_a - cdf_b)))


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Visualize covariate shift simulation")
    p.add_argument("--data_root",    type=str,   default="./data")
    p.add_argument("--dataset",      type=str,   default="cifar10",
                   choices=["cifar10", "stl10"])
    p.add_argument("--pos_classes",  type=int,   nargs="+", default=[0, 1],
                   help="Positive class indices (default: 0 1 = airplane+automobile)")
    p.add_argument("--num_labeled",  type=int,   default=600)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--out",          type=str,   default="figures/shift_analysis.pdf")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_shift_analysis(
        data_root=args.data_root,
        positive_classes=args.pos_classes,
        num_labeled=args.num_labeled,
        thresholds={
            "Heavy":  0.10,
            "Medium": 0.30,
            "Light":  0.50,
        },
        seed=args.seed,
        out_path=args.out,
        dataset_name=args.dataset,
    )
