#!/bin/bash
# 一键运行所有对比实验（PRCV版）
set -e
cd "$(dirname "$0")/.."

echo "====================================="
echo "  PU Learning under Covariate Shift"
echo "  PRCV Experiment Suite"
echo "====================================="

# ---- 1. 主对比实验（三组 + 课程加权）----
echo "[1/4] Main comparison (50 epochs)..."
python main.py \
    --mode all \
    --epochs 50 \
    --lambda_align 0.1 \
    --prior 0.4 \
    --seed 42 \
    --output_dir ./outputs/exp_main

# ---- 2. 消融实验 ----
echo "[2/4] Ablation study..."
python main.py \
    --mode ablation \
    --epochs 30 \
    --seed 42 \
    --output_dir ./outputs/ablation

# ---- 3. 多随机种子（稳定性验证）----
echo "[3/4] Multi-seed stability (seeds=42,123,2024)..."
python main.py \
    --mode all \
    --epochs 30 \
    --multi_seed \
    --output_dir ./outputs/multi_seed

# ---- 4. 偏移强度实验（轻/中/重）----
echo "[4/4] Shift strength experiment..."
python main.py \
    --mode shift_strength \
    --epochs 30 \
    --output_dir ./outputs/shift_strength

echo ""
echo "All experiments done. Results in ./outputs/"
