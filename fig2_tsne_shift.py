"""
Figure 2: 协变量偏移 t-SNE 可视化
=====================================
展示三种偏移强度下有标签正样本与无标签数据的特征分布。

依赖：
    pip install torch torchvision scikit-learn matplotlib numpy

用法：
    # 方式A：使用真实训练好的模型 checkpoint
    python fig2_tsne_shift.py --ckpt outputs/checkpoints/nnpu_best.pt --dataset cifar10

    # 方式B：不传 ckpt，使用随机初始化 backbone（仅验证流程）
    python fig2_tsne_shift.py --dataset cifar10
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.manifold import TSNE
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# 内联 backbone（与 backbone.py 保持一致，避免 import 路径问题）
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class CIFARBackbone(nn.Module):
    def __init__(self, feature_dim=128, dropout=0.3):
        super().__init__()
        self.stem   = nn.Sequential(nn.Conv2d(3,64,3,padding=1,bias=False),
                                    nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.layer1 = nn.Sequential(ResidualBlock(64,64),  ResidualBlock(64,64))
        self.layer2 = nn.Sequential(ResidualBlock(64,128,stride=2), ResidualBlock(128,128))
        self.layer3 = nn.Sequential(ResidualBlock(128,256,stride=2),ResidualBlock(256,256))
        self.pool   = nn.AdaptiveAvgPool2d(1)
        self.drop   = nn.Dropout(dropout)
        self.fc     = nn.Linear(256, feature_dim)
    def forward(self, x):
        out = self.stem(x)
        out = self.layer1(out); out = self.layer2(out); out = self.layer3(out)
        out = self.pool(out).flatten(1)
        out = self.drop(out)
        out = self.fc(out)
        return F.normalize(out, p=2, dim=1)


# ---------------------------------------------------------------------------
# 协变量偏移采样：按像素方差排序，取最简单的 top-θ
# ---------------------------------------------------------------------------

def apply_covariate_shift(images: np.ndarray, labels: np.ndarray,
                          positive_classes: list, theta: float,
                          num_labeled_pos: int = 500,
                          num_unlabeled: int = 3000,
                          seed: int = 42):
    """
    images: [N, H, W, C] uint8
    labels: [N]
    theta:  偏移强度（取最简单的 top-θ 作为有标签正样本候选）

    返回：
        idx_labeled_pos  : 有标签正样本索引（受 shift 影响）
        idx_unlabeled    : 无标签数据索引（含正负混合）
        true_labels      : unlabeled 对应的真实标签（仅用于可视化颜色）
    """
    rng = np.random.default_rng(seed)

    # 正类 / 负类 索引
    is_pos = np.isin(labels, positive_classes)
    pos_idx = np.where(is_pos)[0]
    neg_idx = np.where(~is_pos)[0]

    # 按像素方差打分（越低越"简单"）
    flat = images[pos_idx].astype(np.float32).reshape(len(pos_idx), -1)
    variance = flat.var(axis=1)
    sorted_pos = pos_idx[np.argsort(variance)]            # 从简单到难

    # 有标签候选池 = top-θ 最简单
    pool_size  = max(int(len(sorted_pos) * theta), num_labeled_pos)
    candidate  = sorted_pos[:pool_size]
    idx_labeled_pos = rng.choice(candidate, size=min(num_labeled_pos, len(candidate)),
                                  replace=False)

    # 无标签：从剩余正类 + 全部负类采样
    remaining_pos = np.setdiff1d(pos_idx, idx_labeled_pos)
    unlab_pos = rng.choice(remaining_pos,
                            size=min(int(num_unlabeled * 0.4), len(remaining_pos)),
                            replace=False)
    unlab_neg = rng.choice(neg_idx,
                            size=min(int(num_unlabeled * 0.6), len(neg_idx)),
                            replace=False)
    idx_unlabeled = np.concatenate([unlab_pos, unlab_neg])
    rng.shuffle(idx_unlabeled)

    true_pos_mask = is_pos[idx_unlabeled]
    return idx_labeled_pos, idx_unlabeled, true_pos_mask


# ---------------------------------------------------------------------------
# 特征提取
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(model, images_np, transform, device, batch_size=256):
    """images_np: [N, H, W, C] uint8 → [N, feature_dim] numpy"""
    from PIL import Image
    model.eval()
    feats = []
    for i in range(0, len(images_np), batch_size):
        batch_imgs = images_np[i:i+batch_size]
        tensors = torch.stack([transform(Image.fromarray(img)) for img in batch_imgs])
        tensors = tensors.to(device)
        feat = model(tensors)
        feats.append(feat.cpu().numpy())
    return np.concatenate(feats, axis=0)


# ---------------------------------------------------------------------------
# 绘图主函数
# ---------------------------------------------------------------------------

def plot_tsne_shift(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- 加载数据集 ----------
    print("Loading dataset...")
    if args.dataset == "cifar10":
        raw = datasets.CIFAR10(root=args.data_root, train=True, download=True)
        images = np.array(raw.data)          # [N, 32, 32, 3]
        labels = np.array(raw.targets)
        positive_classes = [0, 1]            # airplane + automobile
        eval_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.4914,0.4822,0.4465],[0.2470,0.2435,0.2616]),
        ])
    else:
        raise NotImplementedError("Only cifar10 supported in this script; extend as needed.")

    # ---------- 加载 / 初始化模型 ----------
    model = CIFARBackbone(feature_dim=128).to(device)
    if args.ckpt:
        state = torch.load(args.ckpt, map_location=device)
        # 兼容 PUClassifier checkpoint（取 backbone 部分）
        backbone_state = {k.replace("backbone.", ""): v
                          for k, v in state.items() if k.startswith("backbone.")}
        if backbone_state:
            model.load_state_dict(backbone_state, strict=False)
            print(f"Loaded backbone from {args.ckpt}")
        else:
            model.load_state_dict(state, strict=False)
            print(f"Loaded model from {args.ckpt}")
    else:
        print("No checkpoint provided — using random initialization for pipeline test.")

    # ---------- 三种偏移强度 ----------
    shift_configs = [
        ("Light\n(θ=0.50)", 0.50,800),
        ("Medium\n(θ=0.30)", 0.30,600),
        ("Heavy\n(θ=0.15)", 0.15,400),
    ]

    # ---------- 画布 ----------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        "t-SNE Visualization of Feature Distributions under Covariate Shift\n"
        "(CIFAR-10, airplane + automobile, positive classes)",
        fontsize=13, fontweight="bold", y=1.02,
    )

    # 颜色方案
    COLOR_LAB_POS  = "#E64B35"   # 有标签正样本 → 红
    COLOR_UNLAB_POS = "#4DBBD5"  # 无标签正样本 → 蓝
    COLOR_UNLAB_NEG = "#B0B0B0"  # 无标签负样本 → 灰

    for ax, (title, theta, num_pos) in zip(axes, shift_configs):
        print(f"\nProcessing shift: {title.strip()} (θ={theta}, labeled pos={num_pos})")

        idx_lab, idx_unlab, unlab_is_pos = apply_covariate_shift(
            images, labels, positive_classes, theta=theta,
            num_labeled_pos=num_pos,
            num_unlabeled=args.num_unlabeled,
            seed=args.seed,
        )

        # 特征提取
        feat_lab   = extract_features(model, images[idx_lab],   eval_tf, device)
        feat_unlab = extract_features(model, images[idx_unlab], eval_tf, device)

        all_feats = np.concatenate([feat_lab, feat_unlab], axis=0)

        # t-SNE（perplexity 视样本量自适应）
        n_total = len(all_feats)
        perplexity = min(40, n_total // 5)
        print(f"  Running t-SNE on {n_total} samples (perplexity={perplexity})...")
        tsne = TSNE(n_components=2, perplexity=perplexity,
                    max_iter=1000, random_state=args.seed, n_jobs=-1)
        emb = tsne.fit_transform(all_feats)

        emb_lab   = emb[:len(feat_lab)]
        emb_unlab = emb[len(feat_lab):]

        # 绘制：先画背景点（无标签），再画前景点（有标签）
        ax.scatter(emb_unlab[~unlab_is_pos, 0], emb_unlab[~unlab_is_pos, 1],
                   c=COLOR_UNLAB_NEG, s=8, alpha=0.4, linewidths=0, label="Unlabeled Neg")
        ax.scatter(emb_unlab[unlab_is_pos, 0],  emb_unlab[unlab_is_pos, 1],
                   c=COLOR_UNLAB_POS, s=10, alpha=0.6, linewidths=0, label="Unlabeled Pos")
        ax.scatter(emb_lab[:, 0], emb_lab[:, 1],
                   c=COLOR_LAB_POS, s=25, alpha=0.9, linewidths=0.3,
                   edgecolors="white", label="Labeled Pos (biased)", zorder=3)

        # 计算并标注分布中心（直观显示 shift 大小）
        center_lab   = emb_lab.mean(axis=0)
        center_unpos = emb_unlab[unlab_is_pos].mean(axis=0)
        ax.plot(*center_lab,   marker="*", ms=14, color=COLOR_LAB_POS,
                markeredgecolor="white", markeredgewidth=0.8, zorder=5)
        ax.plot(*center_unpos, marker="*", ms=14, color=COLOR_UNLAB_POS,
                markeredgecolor="white", markeredgewidth=0.8, zorder=5)
        # 用箭头连接两个中心，表示偏移向量
        ax.annotate("", xy=center_unpos, xytext=center_lab,
                    arrowprops=dict(arrowstyle="->", color="black",
                                   lw=1.5, connectionstyle="arc3,rad=0.1"))

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["top","right","left","bottom"]].set_visible(False)

        # 每个子图标注样本数
        ax.text(0.02, 0.02,
                f"Labeled pos: {len(idx_lab)}\nUnlabeled: {len(idx_unlab)}",
                transform=ax.transAxes, fontsize=8,
                verticalalignment="bottom",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))

    # 统一图例
    legend_handles = [
        mpatches.Patch(color=COLOR_LAB_POS,   label="Labeled Positives (shift-biased)"),
        mpatches.Patch(color=COLOR_UNLAB_POS,  label="Unlabeled Positives (true dist.)"),
        mpatches.Patch(color=COLOR_UNLAB_NEG,  label="Unlabeled Negatives"),
        plt.Line2D([0],[0], marker="*", color="gray", ms=10,
                   linestyle="None", label="Distribution Center"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4,
               fontsize=14, frameon=True, bbox_to_anchor=(0.5, -0.08))

    plt.tight_layout()
    out_path = args.output
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"\nSaved → {out_path}")
    plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figure 2: t-SNE Shift Visualization")
    parser.add_argument("--dataset",          default="cifar10")
    parser.add_argument("--data_root",        default="./data")
    parser.add_argument("--ckpt",             default=None,
                        help="Path to trained PUClassifier checkpoint (.pth)")
    parser.add_argument("--num_labeled_pos",  type=int, default=400)
    parser.add_argument("--num_unlabeled",    type=int, default=2000)
    parser.add_argument("--seed",             type=int, default=42)
    parser.add_argument("--output",           default="fig2_tsne_shift.pdf")
    args = parser.parse_args()
    plot_tsne_shift(args)
