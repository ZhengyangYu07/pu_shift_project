from __future__ import annotations

"""
Run commands:
  python main_baselines.py --mode dataset --dataset cifar10 --shift heavy
  python main_baselines.py --mode full --shift heavy --seeds 42 123 2024
  python main_baselines.py --mode single --dataset cifar100 --method nnpu_mmd --seed 42

This entry runs the non-PULSE/non-PULDA/non-PU-AUC group:
uPU, nnPU, PUc, nnPU+MMD, and nnPU+SelfTrain.
"""

import argparse
import json
import logging
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    ExpConfig,
    DataConfig,
    ModelConfig,
    RFFConfig,
    LossConfig,
    TrainConfig,
    SHIFT_LEVELS,
    NUM_LABELED_POS_BY_DATASET,
    normalize_dataset_name,
    semantic_task_for,
)
from data.dataset import build_dataloaders
from models.classifier import PUClassifier
from trainer.baseline_trainer import BaselineTrainer
from trainer.puc_trainer import PUcTrainer
from trainer.trainer import PUTrainer
from utils.logger import get_logger
from utils.seed import set_seed


logger = logging.getLogger("pu_baselines")

METHODS = ["upu", "nnpu", "puc", "nnpu_mmd", "nnpu_selftrain"]
METHOD_LABELS = {
    "upu": "uPU",
    "nnpu": "nnPU",
    "puc": "PUc",
    "nnpu_mmd": "nnPU+MMD",
    "nnpu_selftrain": "nnPU+SelfTrain",
}


def get_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def parse_class_list(value: Optional[str]) -> List[int]:
    if not value:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def build_cfg(dataset: str, shift: str, args) -> ExpConfig:
    dataset = normalize_dataset_name(dataset)
    task = semantic_task_for(dataset)
    positive_classes = parse_class_list(args.positive_classes) or list(task["positive_classes"])
    negative_classes = parse_class_list(args.negative_classes) or list(task["negative_classes"])
    prior = args.prior if args.prior is not None else float(task["prior"])
    unlabeled_pos_ratio = (
        args.unlabeled_pos_ratio
        if args.unlabeled_pos_ratio is not None
        else float(task["unlabeled_pos_ratio"])
    )
    shift_fraction = args.shift_fraction if args.shift_fraction is not None else SHIFT_LEVELS[shift]
    epochs = args.epochs if args.epochs is not None else 60
    num_labeled_pos = (
        args.num_labeled_pos
        if args.num_labeled_pos is not None
        else NUM_LABELED_POS_BY_DATASET[dataset]
    )

    return ExpConfig(
        data=DataConfig(
            dataset=dataset,
            data_root=args.data_root,
            task_type="semantic",
            positive_classes=positive_classes,
            negative_classes=negative_classes,
            num_labeled_pos=num_labeled_pos,
            num_unlabeled=args.num_unlabeled,
            prior=prior,
            unlabeled_pos_ratio=unlabeled_pos_ratio,
            shift_level=shift,
            shift_fraction=shift_fraction,
            shift_confidence_threshold=shift_fraction,
            selection_scorer_epochs=args.selection_scorer_epochs,
            num_workers=args.num_workers,
            batch_size=args.batch_size,
        ),
        model=ModelConfig(feature_dim=128, dropout=None, temperature=args.temperature),
        rff=RFFConfig(),
        loss=LossConfig(
            prior=prior,
            lambda_align=args.lambda_align,
            lambda_mmd=args.lambda_mmd,
            lambda_self=args.lambda_self,
            self_train_tau=args.self_train_tau,
        ),
        train=TrainConfig(
            epochs=epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            scheduler="cosine",
            selection_metric=args.selection_metric,
            seed=args.seed,
            device=args.device,
            eval_interval=args.eval_interval,
            output_dir=args.output_dir,
        ),
    )


def build_model(cfg: ExpConfig) -> PUClassifier:
    return PUClassifier(
        dataset=cfg.data.dataset,
        feature_dim=cfg.model.feature_dim,
        dropout=cfg.model.dropout,
        rff_dim=cfg.rff.rff_dim,
        rff_bandwidth=cfg.rff.kernel_bandwidth,
        rff_trainable=cfg.rff.trainable,
        temperature=cfg.model.temperature,
    )


def run_one(cfg: ExpConfig, method: str, seed: int) -> Dict:
    set_seed(seed)
    cfg.train.seed = seed
    cfg.train.log_prefix = f"{cfg.data.dataset}_{method}_seed{seed}"
    device = get_device(cfg.train.device)
    lp_loader, ul_loader, val_loader, test_loader = build_dataloaders(
        cfg, shift_mode=True, seed=seed
    )
    model = build_model(cfg)

    if method in {"upu", "nnpu"}:
        trainer = BaselineTrainer(
            model=model,
            labeled_pos_loader=lp_loader,
            unlabeled_loader=ul_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            cfg=cfg,
            device=device,
            baseline_type=method,
        )
    elif method == "puc":
        trainer = PUcTrainer(
            model=model,
            labeled_pos_loader=lp_loader,
            unlabeled_loader=ul_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            cfg=cfg,
            device=device,
        )
    elif method in {"nnpu_mmd", "nnpu_selftrain"}:
        trainer = PUTrainer(
            model=model,
            labeled_pos_loader=lp_loader,
            unlabeled_loader=ul_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            cfg=cfg,
            device=device,
            mode=method,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    result = trainer.train()
    result["method"] = method
    result["label"] = METHOD_LABELS[method]
    result["dataset"] = cfg.data.dataset
    result["positive_classes"] = list(cfg.data.positive_classes)
    result["negative_classes"] = list(cfg.data.negative_classes)
    result["shift_level"] = cfg.data.shift_level
    result["shift_fraction"] = cfg.data.shift_fraction
    result["seed"] = seed
    return result


def summarize(runs: List[Dict]) -> Dict:
    summary = {}
    for method in METHODS:
        method_runs = [r for r in runs if r["method"] == method]
        if not method_runs:
            continue
        summary[method] = {"label": METHOD_LABELS[method]}
        for metric in ["auc_roc", "auc_pr", "f1", "precision", "recall"]:
            values = [float(r.get(metric, float("nan"))) for r in method_runs]
            summary[method][metric] = {
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values)),
                "values": values,
            }
    return summary


def log_table(summary: Dict, dataset: str, shift: str):
    logger.info("")
    logger.info("=" * 78)
    logger.info("BASELINE RESULTS | dataset=%s | shift=%s", dataset.upper(), shift)
    logger.info("=" * 78)
    logger.info("%-18s %12s %12s %12s", "Method", "ROC-AUC", "PR-AUC", "F1")
    logger.info("-" * 78)
    for method in METHODS:
        if method not in summary:
            continue
        row = summary[method]
        logger.info(
            "%-18s %6.4f+-%5.4f %6.4f+-%5.4f %6.4f+-%5.4f",
            row["label"],
            row["auc_roc"]["mean"],
            row["auc_roc"]["std"],
            row["auc_pr"]["mean"],
            row["auc_pr"]["std"],
            row["f1"]["mean"],
            row["f1"]["std"],
        )
    logger.info("=" * 78)


def run_dataset(dataset: str, args) -> Dict:
    cfg = build_cfg(dataset, args.shift, args)
    methods = METHODS if args.method == "all" else [args.method]
    runs = []
    for seed in args.seeds:
        for method in methods:
            logger.info(
                "Running %s | dataset=%s | shift=%s | seed=%d | pos=%s | neg=%s",
                METHOD_LABELS[method],
                cfg.data.dataset,
                cfg.data.shift_level,
                seed,
                cfg.data.positive_classes,
                cfg.data.negative_classes or "all remaining",
            )
            runs.append(run_one(cfg, method, seed))
    summary = summarize(runs)
    log_table(summary, cfg.data.dataset, args.shift)
    return {"runs": runs, "summary": summary}


def save_json(obj: Dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    logger.info("Saved results to %s", path)


def main():
    global logger
    parser = argparse.ArgumentParser(description="Semantic PU baselines")
    parser.add_argument("--mode", choices=["single", "dataset", "full"], default="dataset")
    parser.add_argument("--dataset", choices=["mnist", "fmnist", "fashionmnist", "cifar10", "cifar100"], default="cifar10")
    parser.add_argument("--method", choices=["all"] + METHODS, default="all")
    parser.add_argument("--shift", choices=["light", "medium", "heavy"], default="heavy")
    parser.add_argument("--shift_fraction", type=float, default=None)
    parser.add_argument("--positive_classes", type=str, default=None)
    parser.add_argument("--negative_classes", type=str, default=None)
    parser.add_argument("--prior", type=float, default=None)
    parser.add_argument("--unlabeled_pos_ratio", type=float, default=None)
    parser.add_argument("--num_labeled_pos", type=int, default=None,
                        help="0 means use all positives in the top-theta confidence pool")
    parser.add_argument("--num_unlabeled", type=int, default=10000)
    parser.add_argument("--selection_scorer_epochs", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Training epochs. Default: 60")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lambda_align", type=float, default=0.3)
    parser.add_argument("--lambda_mmd", type=float, default=0.3)
    parser.add_argument("--lambda_self", type=float, default=0.5)
    parser.add_argument("--self_train_tau", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--eval_interval", type=int, default=2)
    parser.add_argument(
        "--selection_metric",
        choices=["auc_roc", "auc_pr", "balanced"],
        default="balanced",
        help="Validation metric used to save the best checkpoint.",
    )
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    if args.mode == "single":
        args.seeds = [args.seed]

    get_logger("pu_baselines", log_dir=os.path.join(args.output_dir, "logs"))
    datasets = ["mnist", "fmnist", "cifar10", "cifar100"] if args.mode == "full" else [args.dataset]

    all_results = {}
    for dataset in datasets:
        all_results[normalize_dataset_name(dataset)] = run_dataset(dataset, args)

    suffix = "full" if args.mode == "full" else normalize_dataset_name(args.dataset)
    out_path = os.path.join(args.output_dir, f"semantic_baselines_{suffix}_{args.shift}.json")
    save_json(all_results, out_path)


if __name__ == "__main__":
    main()
