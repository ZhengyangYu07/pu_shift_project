"""
协变量偏移可视化（论文附录图）
展示偏移代理指标的直觉证明：

  Fig C（上）：正类中 方差最低的 N 张图（对应 labeled_pos 候选池）
  Fig D（下）：正类中 方差最高的 N 张图（被偏移排除在外的样本）

直觉：上排图像应明显比下排"简单/典型"——背景干净、姿态标准，
      这直观验证了"方差倒数 ≈ 视觉简单度"的代理假设。

用法：
  python visualize_shift_appendix.py                              # 默认 airplane+automobile
  python visualize_shift_appendix.py --pos_classes 2 3           # bird+cat
  python visualize_shift_appendix.py --dataset stl10 --pos_classes 0 2
  python visualize_shift_appendix.py --n_cols 6 --n_rows 3       # 更多样本

输出：
  figures/shift_appendix_<class>.pdf / .png
"""

import argparse
import os
import sys
import logging

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(__file__))

plt.rcParams.update({
    "font.family":     "DejaVu Serif",
    "font.size":       9,
    "axes.titlesize":  8,
    "figure.dpi":      150,
})

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# CIFAR-10 类别名
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]
STL10_CLASSES   = ["airplane", "bird", "car", "cat", "deer",
                   "dog", "horse", "monkey", "ship", "truck"]

# 颜色
C_SIMPLE  = "#2166ac"   # 低方差/简单 - 蓝
C_COMPLEX = "#d73027"   # 高方差/复杂 - 红


def compute_variance_all(raw_dataset, pos_indices, tf):
    """计算正类所有样本的方差，返回 (方差数组, 对应原始图像列表)。"""
    variances = []
    for idx in pos_indices:
        img, _ = raw_dataset[int(idx)]
        tensor = tf(img) if not isinstance(img, torch.Tensor) else img
        variances.append(tensor.numpy().var(axis=(1, 2)).mean())
    return np.array(variances)


def denormalize(tensor: np.ndarray, dataset_name: str) -> np.ndarray:
    """将归一化 tensor 转回 [0,1] RGB，用于 imshow。"""
    if dataset_name == "stl10":
        mean = np.array([0.4467, 0.4398, 0.4066])
        std  = np.array([0.2603, 0.2566, 0.2713])
    else:
        mean = np.array([0.4914, 0.4822, 0.4465])
        std  = np.array([0.2470, 0.2435, 0.2616])
    img = tensor.transpose(1, 2, 0)   # CHW → HWC
    img = img * std + mean
    return np.clip(img, 0, 1)


def plot_sample_grid(
    data_root: str,
    positive_classes: list,
    n_cols: int,
    n_rows: int,
    seed: int,
    out_path: str,
    dataset_name: str = "cifar10",
):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # ---------- 加载 ----------
    logger.info(f"Loading {dataset_name}...")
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
        class_names = STL10_CLASSES
    else:
        raw = datasets.CIFAR10(root=data_root, train=True, download=True)
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2470, 0.2435, 0.2616],
            ),
        ])
        class_names = CIFAR10_CLASSES

    all_targets = np.array(raw.targets)

    # 训练池划分（与 dataset.py 一致）
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(len(raw))
    val_size = 500 if dataset_name == "stl10" else 2000
    pu_train_indices = shuffled[val_size:]

    pu_targets = all_targets[pu_train_indices]
    pos_local  = np.where(np.isin(pu_targets, positive_classes))[0]
    pos_global = pu_train_indices[pos_local]

    logger.info(f"Computing variance for {len(pos_global)} positive samples...")
    variances = compute_variance_all(raw, pos_global, tf)

    n_show = n_cols * n_rows
    sort_idx = np.argsort(variances)          # 升序：低方差在前

    # 均匀采样（避免只选极端值）
    low_pool  = sort_idx[: max(n_show * 3, 60)]     # 最简单的前 3× 池
    high_pool = sort_idx[-max(n_show * 3, 60):]     # 最复杂的后 3× 池
    rng2 = np.random.RandomState(seed + 1)
    low_sel  = rng2.choice(low_pool,  size=n_show, replace=False)
    high_sel = rng2.choice(high_pool, size=n_show, replace=False)

    # 按方差排序展示（内部从低到高/高到低）
    low_sel  = low_sel[np.argsort(variances[low_sel])]
    high_sel = high_sel[np.argsort(variances[high_sel])[::-1]]

    # ---------- 类别标签 ----------
    class_label = " + ".join(class_names[c] for c in positive_classes)

    # ---------- 绘图 ----------
    n_block_rows = n_rows
    fig_h = n_block_rows * 2 + 1.8   # 动态高度
    fig = plt.figure(figsize=(n_cols * 0.95 + 0.4, fig_h))

    # 两块：上=简单，下=复杂
    outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.42,
                              top=0.90, bottom=0.04, left=0.02, right=0.98)

    titles = [
        (low_sel,  f"Low-variance positives (labeled set candidates, $\\theta$=0.10)",
         C_SIMPLE),
        (high_sel, f"High-variance positives (excluded by selection bias, $\\theta$=0.10)",
         C_COMPLEX),
    ]

    for block_i, (indices, block_title, border_color) in enumerate(titles):
        inner = gridspec.GridSpecFromSubplotSpec(
            n_rows, n_cols, subplot_spec=outer[block_i],
            wspace=0.05, hspace=0.20,
        )
        for i, sel_i in enumerate(indices):
            r, c = divmod(i, n_cols)
            ax = fig.add_subplot(inner[r, c])
            global_idx = pos_global[sel_i]
            img_raw, _ = raw[int(global_idx)]
            img_t = tf(img_raw).numpy()
            img_show = denormalize(img_t, dataset_name)
            ax.imshow(img_show, interpolation="bilinear")

            # 方差数值标注（右下角）
            var_val = variances[sel_i]
            ax.text(img_show.shape[1] - 1, img_show.shape[0] - 1,
                    f"{var_val:.3f}",
                    fontsize=5.5, color="white", ha="right", va="bottom",
                    bbox=dict(facecolor="black", alpha=0.45, pad=0.8,
                              boxstyle="round,pad=0.2"))
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(1.0)
            ax.set_xticks([])
            ax.set_yticks([])

        # 块标题
        block_ax = fig.add_subplot(outer[block_i])
        block_ax.set_axis_off()
        block_ax.set_title(block_title, fontsize=8, color=border_color,
                           fontweight="bold", pad=4, loc="left")

    # 总标题
    fig.suptitle(
        f"Covariate shift evidence — {dataset_name.upper()} | positive: {class_label}\n"
        f"Numbers = per-image variance (lower = simpler, higher = more complex)",
        fontsize=8.5, y=0.97,
    )

    # ---------- 保存 ----------
    pdf_path = out_path if out_path.endswith(".pdf") else out_path + ".pdf"
    png_path = pdf_path.replace(".pdf", ".png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)

    logger.info(f"Saved: {pdf_path}")
    logger.info(f"Saved: {png_path}")

    # ---------- 统计摘要 ----------
    print("\n" + "=" * 50)
    print("  Sample grid statistics")
    print("=" * 50)
    print(f"  Low-var  (simple)  : "
          f"var range [{variances[low_sel].min():.4f}, {variances[low_sel].max():.4f}]"
          f"  mean={variances[low_sel].mean():.4f}")
    print(f"  High-var (complex) : "
          f"var range [{variances[high_sel].min():.4f}, {variances[high_sel].max():.4f}]"
          f"  mean={variances[high_sel].mean():.4f}")
    ratio = variances[high_sel].mean() / (variances[low_sel].mean() + 1e-8)
    print(f"  Variance ratio (high/low): {ratio:.1f}×")
    print("=" * 50)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Appendix: sample grid for shift simulation evidence"
    )
    p.add_argument("--data_root",   type=str, default="./data")
    p.add_argument("--dataset",     type=str, default="cifar10",
                   choices=["cifar10", "stl10"])
    p.add_argument("--pos_classes", type=int, nargs="+", default=[0, 1])
    p.add_argument("--n_cols",      type=int, default=8,
                   help="Images per row (default 8)")
    p.add_argument("--n_rows",      type=int, default=3,
                   help="Rows per block (default 3)")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--out",         type=str, default=None,
                   help="Output path (default: figures/shift_appendix_<classes>.pdf)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.out is None:
        cls_str = "_".join(map(str, args.pos_classes))
        args.out = f"figures/shift_appendix_{args.dataset}_cls{cls_str}.pdf"
    plot_sample_grid(
        data_root=args.data_root,
        positive_classes=args.pos_classes,
        n_cols=args.n_cols,
        n_rows=args.n_rows,
        seed=args.seed,
        out_path=args.out,
        dataset_name=args.dataset,
    )
