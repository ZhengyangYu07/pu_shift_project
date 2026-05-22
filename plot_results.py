"""
论文图表生成脚本
生成符合 PRCV 投稿要求的高质量图表（300 DPI，PDF + PNG 双格式）

运行方式：
    python plot_results.py

输出目录：
    outputs/figures/
        fig1_main_comparison.pdf / .png
        fig2_ablation.pdf / .png
        fig3_multiseed.pdf / .png
        fig4_shift_strength.pdf / .png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator

# ---------------------------------------------------------------------------
# 全局样式设置（模拟 IEEE/PRCV 风格）
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family":        "DejaVu Sans",   # 无衬线，接近 Arial
    "font.size":          9,
    "axes.titlesize":     10,
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "legend.fontsize":    8,
    "legend.framealpha":  0.9,
    "legend.edgecolor":   "#cccccc",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.color":         "#e0e0e0",
    "grid.linewidth":     0.5,
    "grid.linestyle":     "--",
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
})

# 颜色方案（colorblind-friendly）
C_CLEAN  = "#4878CF"   # 蓝
C_SHIFT  = "#A8A8A8"   # 灰
C_ALIGN  = "#D65F5F"   # 红
C_MMD    = "#6ACC65"   # 绿（消融B）
C_CURR   = "#D65F5F"   # 红（消融C，即本文方法）
C_NOSG   = "#B47CC7"   # 紫（消融D）

OUT_DIR = "outputs/figures"
os.makedirs(OUT_DIR, exist_ok=True)

def save(fig, name):
    for ext in ("pdf", "png"):
        path = os.path.join(OUT_DIR, f"{name}.{ext}")
        fig.savefig(path)
        print(f"  saved: {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1：主对比实验
# ---------------------------------------------------------------------------
def fig1_main_comparison():
    methods = ["nnPU\n(Clean)", "nnPU\n(Shift)", "nnPU+Align\n(Ours)"]
    auc_roc = [0.6416, 0.6312, 0.6681]
    auc_pr  = [0.3148, 0.2668, 0.3328]
    f1      = [0.3911, 0.3781, 0.4067]

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(5.0, 3.2))

    bars1 = ax.bar(x - width, auc_roc, width, label="AUC-ROC",
                   color=[C_CLEAN, C_SHIFT, C_ALIGN], edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x,          auc_pr,  width, label="AUC-PR",
                   color=[C_CLEAN, C_SHIFT, C_ALIGN], edgecolor="white", linewidth=0.5,
                   hatch="///", alpha=0.85)
    bars3 = ax.bar(x + width,  f1,      width, label="F1",
                   color=[C_CLEAN, C_SHIFT, C_ALIGN], edgecolor="white", linewidth=0.5,
                   hatch="...", alpha=0.85)

    # 数值标注
    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0.22, 0.76)
    ax.set_ylabel("Score")
    ax.yaxis.set_minor_locator(MultipleLocator(0.05))

    # 图例：颜色 = 方法，填充 = 指标
    patch_clean = mpatches.Patch(color=C_CLEAN, label="nnPU (Clean)")
    patch_shift = mpatches.Patch(color=C_SHIFT, label="nnPU (Shift)")
    patch_align = mpatches.Patch(color=C_ALIGN, label="nnPU+Align (Ours)")
    patch_roc   = mpatches.Patch(facecolor="white", edgecolor="#555", label="AUC-ROC")
    patch_pr    = mpatches.Patch(facecolor="white", edgecolor="#555", hatch="///", label="AUC-PR")
    patch_f1    = mpatches.Patch(facecolor="white", edgecolor="#555", hatch="...", label="F1")

    leg1 = ax.legend(handles=[patch_clean, patch_shift, patch_align],
                     loc="upper left", title="Method", title_fontsize=7, ncol=1)
    ax.add_artist(leg1)
    ax.legend(handles=[patch_roc, patch_pr, patch_f1],
              loc="upper right", title="Metric", title_fontsize=7, ncol=1)

    fig.tight_layout()
    save(fig, "fig1_main_comparison")


# ---------------------------------------------------------------------------
# Figure 2：消融实验
# ---------------------------------------------------------------------------
def fig2_ablation():
    labels   = ["A: nnPU\nonly", "B: +MMD\n(no curr.)", "C: +MMD\n+curr. (Ours)", "D: +MMD\n+curr. (no SG)"]
    auc_roc  = [0.6312, 0.6756, 0.6681, 0.6519]
    f1_vals  = [0.3781, 0.4000, 0.4067, 0.3833]
    colors   = [C_SHIFT, C_MMD, C_ALIGN, C_NOSG]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(5.5, 3.2))

    bars1 = ax.bar(x - width/2, auc_roc, width, color=colors,
                   edgecolor="white", linewidth=0.5, label="AUC-ROC")
    bars2 = ax.bar(x + width/2, f1_vals, width, color=colors,
                   edgecolor="white", linewidth=0.5, hatch="///", alpha=0.85, label="F1")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.32, 0.72)
    ax.set_ylabel("Score")

    patch_roc = mpatches.Patch(facecolor="white", edgecolor="#555", label="AUC-ROC")
    patch_f1  = mpatches.Patch(facecolor="white", edgecolor="#555", hatch="///", label="F1")
    ax.legend(handles=[patch_roc, patch_f1], loc="upper left")

    # 标注最优
    ax.annotate("best F1", xy=(2 + width/2, f1_vals[2]),
                xytext=(2 + width/2 + 0.35, f1_vals[2] + 0.03),
                arrowprops=dict(arrowstyle="->", color="#555", lw=0.8),
                fontsize=7, color="#555")

    fig.tight_layout()
    save(fig, "fig2_ablation")


# ---------------------------------------------------------------------------
# Figure 3：多种子稳定性（mean ± std）
# ---------------------------------------------------------------------------
def fig3_multiseed():
    methods = ["nnPU\n(Clean)", "nnPU\n(Shift)", "nnPU+Align\n(Ours)"]

    data = {
        "AUC-ROC": {"mean": [0.7105, 0.6276, 0.6704], "std": [0.0489, 0.0112, 0.0243]},
        "AUC-PR":  {"mean": [0.3578, 0.3066, 0.3401], "std": [0.0304, 0.0324, 0.0070]},
        "F1":      {"mean": [0.4325, 0.3689, 0.4000], "std": [0.0305, 0.0082, 0.0194]},
    }

    x = np.arange(len(methods))
    width = 0.25
    offsets = [-width, 0, width]
    hatches = ["", "///", "..."]
    metric_colors = [C_CLEAN, C_MMD, C_NOSG]

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for i, (metric, vals) in enumerate(data.items()):
        means = np.array(vals["mean"])
        stds  = np.array(vals["std"])
        bars = ax.bar(x + offsets[i], means, width,
                      color=[metric_colors[i]] * 3,
                      edgecolor="white", linewidth=0.5,
                      hatch=hatches[i], alpha=0.9,
                      label=metric,
                      yerr=stds, capsize=3,
                      error_kw=dict(elinewidth=0.8, ecolor="#555", capthick=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0.22, 0.82)
    ax.set_ylabel("Score (mean ± std, 3 seeds)")
    ax.legend(loc="upper right")

    # std 文字标注（仅 nnPU+Align 列）
    align_idx = 2
    for i, (metric, vals) in enumerate(data.items()):
        std = vals["std"][align_idx]
        mean = vals["mean"][align_idx]
        ax.text(align_idx + offsets[i], mean + vals["std"][align_idx] + 0.015,
                f"±{std:.3f}", ha="center", va="bottom", fontsize=5.5, color="#555")

    fig.tight_layout()
    save(fig, "fig3_multiseed")


# ---------------------------------------------------------------------------
# Figure 4：偏移强度实验
# ---------------------------------------------------------------------------
def fig4_shift_strength():
    levels    = ["Light\n(top 50%)", "Medium\n(top 30%)", "Heavy\n(top 10%)"]
    shift_auc = [0.6167, 0.4857, 0.4638]
    align_auc = [0.6921, 0.6528, 0.4999]
    deltas    = [a - s for a, s in zip(align_auc, shift_auc)]

    x = np.arange(len(levels))
    width = 0.32

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.2),
                                    gridspec_kw={"width_ratios": [2, 1]})

    # 左：分组柱状图
    b1 = ax1.bar(x - width/2, shift_auc, width, color=C_SHIFT,
                 edgecolor="white", label="nnPU (Shift)")
    b2 = ax1.bar(x + width/2, align_auc, width, color=C_ALIGN,
                 edgecolor="white", label="nnPU+Align (Ours)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                     f"{h:.3f}", ha="center", va="bottom", fontsize=6.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(levels)
    ax1.set_ylim(0.38, 0.76)
    ax1.set_ylabel("AUC-ROC")
    ax1.legend(loc="upper right", fontsize=7)

    # 右：Δ 提升柱状图
    bar_colors = [C_ALIGN if d == max(deltas) else C_SHIFT for d in deltas]
    bars_d = ax2.bar(x, deltas, 0.5, color=bar_colors, edgecolor="white")
    for bar, d in zip(bars_d, deltas):
        ax2.text(bar.get_x() + bar.get_width() / 2, d + 0.003,
                 f"+{d:.3f}", ha="center", va="bottom", fontsize=7)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["L", "M", "H"])
    ax2.set_ylim(0, 0.22)
    ax2.set_ylabel("Δ AUC-ROC (Align − Shift)")
    ax2.set_title("Improvement", fontsize=9)

    fig.tight_layout()
    save(fig, "fig4_shift_strength")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def fig5_baseline_compare():
    methods  = ["uPU", "nnPU", "PULSE", "Ours\n(nnPU+Align)"]
    auc_roc  = [0.4842, 0.6724, 0.6582, 0.6744]
    auc_pr   = [0.5450, 0.3449, 0.3353, 0.3475]
    f1_vals  = [0.3325, 0.3938, 0.3940, 0.3989]

    # uPU 用不同颜色标记（结果异常）
    C_UPU    = "#E8A838"   # 橙，表示异常
    C_NNPU   = "#A8A8A8"   # 灰
    C_PULSE  = "#B47CC7"   # 紫
    colors   = [C_UPU, C_NNPU, C_PULSE, C_ALIGN]

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(6.0, 3.5))

    bars1 = ax.bar(x - width, auc_roc, width, color=colors,
                   edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x,          auc_pr,  width, color=colors,
                   edgecolor="white", linewidth=0.5, hatch="///", alpha=0.85)
    bars3 = ax.bar(x + width,  f1_vals, width, color=colors,
                   edgecolor="white", linewidth=0.5, hatch="...", alpha=0.85)

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=6.0)

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0.28, 0.68)
    ax.set_ylabel("Score")

    # 图例
    patch_roc  = mpatches.Patch(facecolor="white", edgecolor="#555", label="AUC-ROC")
    patch_pr   = mpatches.Patch(facecolor="white", edgecolor="#555", hatch="///", label="AUC-PR")
    patch_f1   = mpatches.Patch(facecolor="white", edgecolor="#555", hatch="...", label="F1")
    ax.legend(handles=[patch_roc, patch_pr, patch_f1], loc="upper left", fontsize=7)

    # 标注 uPU AUC-PR 异常
    ax.annotate("inflated\n(no nnPU\nconstraint)",
                xy=(0, auc_pr[0]),
                xytext=(0.55, 0.56),
                arrowprops=dict(arrowstyle="->", color="#888", lw=0.8),
                fontsize=6.5, color="#888", ha="center")

    # 标注本文方法最优
    best_bar = bars3[3]
    ax.annotate("best",
                xy=(best_bar.get_x() + best_bar.get_width()/2, f1_vals[3]),
                xytext=(best_bar.get_x() + best_bar.get_width()/2 + 0.3, f1_vals[3] + 0.025),
                arrowprops=dict(arrowstyle="->", color=C_ALIGN, lw=0.8),
                fontsize=7, color=C_ALIGN)

    # 高亮本文方法列背景
    ax.axvspan(2.6, 3.6, alpha=0.06, color=C_ALIGN, zorder=0)

    fig.tight_layout()
    save(fig, "fig5_baseline_compare")


# ---------------------------------------------------------------------------
# Figure 6：多数据集泛化性实验
# ---------------------------------------------------------------------------
def fig6_multi_dataset():
    datasets  = ["airplane+auto\n[0,1]", "bird+cat\n[2,3]", "frog+horse\n[6,7]"]
    shift_auc = [0.6312, 0.4883, 0.5311]
    align_auc = [0.6681, 0.5172, 0.5311]
    deltas    = [a - s for a, s in zip(align_auc, shift_auc)]

    x = np.arange(len(datasets))
    width = 0.32

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.2),
                                    gridspec_kw={"width_ratios": [2, 1]})

    # 左：分组柱状图
    b1 = ax1.bar(x - width/2, shift_auc, width, color=C_SHIFT,
                 edgecolor="white", label="nnPU (Shift)")
    b2 = ax1.bar(x + width/2, align_auc, width, color=C_ALIGN,
                 edgecolor="white", label="nnPU+Align (Ours)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                     f"{h:.3f}", ha="center", va="bottom", fontsize=6.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, fontsize=7.5)
    ax1.set_ylim(0.38, 0.76)
    ax1.set_ylabel("AUC-ROC")
    ax1.legend(loc="upper right", fontsize=7)

    # 右：Δ 柱状图，frog+horse 用灰色标记无提升
    bar_colors = []
    for d in deltas:
        if d > 0.01:
            bar_colors.append(C_ALIGN)
        elif d < 0.001:
            bar_colors.append(C_SHIFT)
        else:
            bar_colors.append("#CCCCCC")

    bars_d = ax2.bar(x, deltas, 0.5, color=bar_colors, edgecolor="white")
    for bar, d in zip(bars_d, deltas):
        label = f"+{d:.3f}" if d >= 0.001 else "0.000"
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 max(d, 0.001) + 0.002,
                 label, ha="center", va="bottom", fontsize=7)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["[0,1]", "[2,3]", "[6,7]"], fontsize=8)
    ax2.set_ylim(0, 0.06)
    ax2.set_ylabel("Δ AUC-ROC")
    ax2.set_title("Improvement", fontsize=9)

    # 标注 frog+horse 无提升原因
    ax2.annotate("low shift\nintensity",
                 xy=(2, 0.001), xytext=(1.5, 0.035),
                 arrowprops=dict(arrowstyle="->", color="#888", lw=0.7),
                 fontsize=6.5, color="#888", ha="center")

    fig.tight_layout()
    save(fig, "fig6_multi_dataset")


if __name__ == "__main__":
    print("Generating figures...")
    fig1_main_comparison()
    fig2_ablation()
    fig3_multiseed()
    fig4_shift_strength()
    fig5_baseline_compare()
    fig6_multi_dataset()
    print(f"\nAll figures saved to ./{OUT_DIR}/")
    print("Files: fig1~fig6, each in .pdf and .png (300 DPI)")
