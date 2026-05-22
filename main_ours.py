"""
Run commands:
  python main_ours.py --mode dataset --dataset cifar10 --shift heavy
  python main_ours.py --mode full --shift heavy --seeds 42 123 2024
  python main_ours.py --mode single --dataset cifar100 --method ours --seed 42

This entry runs the shift-aware group:
PULSE, PULDA, PU-AUC, and Ours.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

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
from losses.pulda import pulda_loss
from losses.puauc import IWEstimatorForAUC, iw_estimator_loss_auc, puauc_loss
from models.classifier import PUClassifier
from trainer.baseline_trainer import BaselineTrainer
from trainer.trainer import PUTrainer
from utils.logger import get_logger
from utils.metrics import compute_metrics, find_best_threshold_f1
from utils.seed import set_seed


logger = logging.getLogger("pu_ours")

METHODS = ["pulse", "pulda", "puauc", "ours", "ours_kmm"]
METHOD_LABELS = {
    "pulse": "PULSE",
    "pulda": "PULDA",
    "puauc": "PU-AUC",
    "ours": "Ours",
    "ours_kmm": "Ours-KMM",
}


def get_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def parse_class_list(value: str | None) -> list[int]:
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

    cfg = ExpConfig(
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
            tau_start=args.tau_start,
            tau_end=args.tau_end,
            use_curriculum=True,
            use_shift_correction=True,
            stop_gradient_weight=True,
            use_adaptive_bandwidth=True,
            align_ramp_epochs=args.align_ramp_epochs,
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
    cfg.loss.puauc_alpha = args.puauc_alpha
    cfg.loss.puauc_beta = args.puauc_beta
    cfg.loss.csca_gate_temperature = args.csca_gate_temperature
    cfg.loss.csca_separation_margin = args.csca_separation_margin
    cfg.loss.csca_separation_weight = args.csca_separation_weight
    cfg.loss.csca_min_active_ratio = args.csca_min_active_ratio
    cfg.loss.csca_max_active_ratio = (
        args.csca_max_active_ratio
        if args.csca_max_active_ratio is not None
        else prior
    )
    cfg.loss.kmm_weight_lr = args.kmm_weight_lr
    cfg.loss.kmm_var_reg = args.kmm_var_reg
    cfg.loss.kmm_weight_clip = args.kmm_weight_clip
    cfg.loss.kmm_ema_decay = args.kmm_ema_decay
    return cfg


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


@torch.no_grad()
def _eval_loader(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        prob, _ = model(x)
        all_probs.append(prob.cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def _metrics_from_loader(model, loader, device, threshold=None):
    y_true, y_score = _eval_loader(model, loader, device)
    if threshold is None:
        threshold, _ = find_best_threshold_f1(y_true, y_score)
    return compute_metrics(y_true, y_score, threshold=threshold), float(threshold)


def _selection_score(metrics, selection_metric):
    if selection_metric == "auc_roc":
        return float(metrics["auc_roc"])
    if selection_metric == "auc_pr":
        return float(metrics["auc_pr"])
    if selection_metric == "balanced":
        return 0.4 * float(metrics["auc_roc"]) + 0.6 * float(metrics["auc_pr"])
    raise ValueError(f"Unknown selection_metric: {selection_metric}")


class PULDATrainer:
    def __init__(self, model, lp_loader, ul_loader, val_loader, test_loader,
                 cfg, device, lambda_lda=1.0, lambda_margin=0.0,
                 lambda_ent=0.0, margin=0.1):
        self.model = model.to(device)
        self.lp_loader = lp_loader
        self.ul_loader = ul_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.cfg = cfg
        self.device = device
        self.lambda_lda = lambda_lda
        self.lambda_margin = lambda_margin
        self.lambda_ent = lambda_ent
        self.margin = margin
        self.selection_metric = getattr(cfg.train, "selection_metric", "auc_roc")
        self.optimizer = optim.AdamW(
            model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.train.epochs, eta_min=1e-6
        )
        self.best_val_score = -1.0
        self.best_threshold = 0.5
        self.best_state = None

    def train(self):
        logger.info(
            "[PULDA] Training for %d epochs | lambda_lda=%.3f "
            "lambda_margin=%.3f lambda_ent=%.3f",
            self.cfg.train.epochs,
            self.lambda_lda,
            self.lambda_margin,
            self.lambda_ent,
        )
        logger.info("[PULDA] Checkpoint selection metric: %s", self.selection_metric)
        for epoch in range(1, self.cfg.train.epochs + 1):
            self._train_epoch()
            self.scheduler.step()
            if epoch % self.cfg.train.eval_interval == 0 or epoch == self.cfg.train.epochs:
                val_metrics, threshold = _metrics_from_loader(
                    self.model, self.val_loader, self.device
                )
                logger.info(
                    "[PULDA] Epoch [%3d/%3d] Val AUC-ROC=%.4f AUC-PR=%.4f F1=%.4f",
                    epoch,
                    self.cfg.train.epochs,
                    val_metrics["auc_roc"],
                    val_metrics["auc_pr"],
                    val_metrics["f1"],
                )
                score = _selection_score(val_metrics, self.selection_metric)
                if score > self.best_val_score:
                    self.best_val_score = score
                    self.best_threshold = threshold
                    self.best_state = {
                        k: v.cpu().clone() for k, v in self.model.state_dict().items()
                    }
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        metrics, _ = _metrics_from_loader(
            self.model, self.test_loader, self.device, self.best_threshold
        )
        logger.info(
            "[PULDA] Test AUC-ROC=%.4f AUC-PR=%.4f F1=%.4f "
            "(best val %s=%.4f, threshold=%.3f)",
            metrics["auc_roc"],
            metrics["auc_pr"],
            metrics["f1"],
            self.selection_metric,
            self.best_val_score,
            self.best_threshold,
        )
        metrics["mode"] = "pulda"
        metrics["selection_metric"] = self.selection_metric
        metrics["best_val_score"] = self.best_val_score
        return metrics

    def _train_epoch(self):
        self.model.train()
        lp_iter = iter(self.lp_loader)
        for x_u, _ in self.ul_loader:
            try:
                x_p, _ = next(lp_iter)
            except StopIteration:
                lp_iter = iter(self.lp_loader)
                x_p, _ = next(lp_iter)
            x_p = x_p.to(self.device, non_blocking=True)
            x_u = x_u.to(self.device, non_blocking=True)
            self.optimizer.zero_grad()
            p_p, _ = self.model(x_p)
            p_u, _ = self.model(x_u)
            loss = pulda_loss(
                p_p,
                p_u,
                self.cfg.loss.prior,
                lambda_lda=self.lambda_lda,
                lambda_margin=self.lambda_margin,
                lambda_ent=self.lambda_ent,
                margin=self.margin,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()


class PUAUCTrainer:
    def __init__(self, model, lp_loader, ul_loader, val_loader, test_loader,
                 cfg, device, alpha=0.1, beta=0.5):
        self.model = model.to(device)
        self.lp_loader = lp_loader
        self.ul_loader = ul_loader
        self.target_ul_loader = ul_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.cfg = cfg
        self.device = device
        self.alpha = alpha
        self.beta = beta
        self.iw_estimator = IWEstimatorForAUC(
            cfg.model.feature_dim,
            alpha=alpha,
        ).to(device)
        self.optimizer_cls = optim.AdamW(
            model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )
        self.optimizer_iw = optim.Adam(self.iw_estimator.parameters(), lr=cfg.train.lr * 2)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_cls, T_max=cfg.train.epochs, eta_min=1e-6
        )
        self.selection_metric = getattr(cfg.train, "selection_metric", "auc_roc")
        self.best_val_score = -1.0
        self.best_threshold = 0.5
        self.best_state = None

    def train(self):
        logger.info(
            "[PU-AUC] Training for %d epochs (Eq.20/Eq.23, alpha=%.3f, beta=%.3f)",
            self.cfg.train.epochs,
            self.alpha,
            self.beta,
        )
        logger.info(
            "[PU-AUC] No separate target-U split is defined; using train U as U_te "
            "to avoid training on the held-out test set."
        )
        logger.info("[PU-AUC] Checkpoint selection metric: %s", self.selection_metric)
        for epoch in range(1, self.cfg.train.epochs + 1):
            self._train_epoch()
            self.scheduler.step()
            if epoch % self.cfg.train.eval_interval == 0 or epoch == self.cfg.train.epochs:
                val_metrics, threshold = _metrics_from_loader(
                    self.model, self.val_loader, self.device
                )
                logger.info(
                    "[PU-AUC] Epoch [%3d/%3d] Val AUC-ROC=%.4f AUC-PR=%.4f F1=%.4f",
                    epoch,
                    self.cfg.train.epochs,
                    val_metrics["auc_roc"],
                    val_metrics["auc_pr"],
                    val_metrics["f1"],
                )
                score = _selection_score(val_metrics, self.selection_metric)
                if score > self.best_val_score:
                    self.best_val_score = score
                    self.best_threshold = threshold
                    self.best_state = {
                        k: v.cpu().clone() for k, v in self.model.state_dict().items()
                    }
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        metrics, _ = _metrics_from_loader(
            self.model, self.test_loader, self.device, self.best_threshold
        )
        logger.info(
            "[PU-AUC] Test AUC-ROC=%.4f AUC-PR=%.4f F1=%.4f "
            "(best val %s=%.4f, threshold=%.3f)",
            metrics["auc_roc"],
            metrics["auc_pr"],
            metrics["f1"],
            self.selection_metric,
            self.best_val_score,
            self.best_threshold,
        )
        metrics["mode"] = "puauc"
        metrics["selection_metric"] = self.selection_metric
        metrics["best_val_score"] = self.best_val_score
        return metrics

    def _train_epoch(self):
        self.model.train()
        self.iw_estimator.train()
        lp_iter = iter(self.lp_loader)
        target_ul_iter = iter(self.target_ul_loader)
        for x_u, _ in self.ul_loader:
            try:
                x_p, _ = next(lp_iter)
            except StopIteration:
                lp_iter = iter(self.lp_loader)
                x_p, _ = next(lp_iter)
            try:
                x_te, _ = next(target_ul_iter)
            except StopIteration:
                target_ul_iter = iter(self.target_ul_loader)
                x_te, _ = next(target_ul_iter)
            x_p = x_p.to(self.device, non_blocking=True)
            x_u = x_u.to(self.device, non_blocking=True)
            x_te = x_te.to(self.device, non_blocking=True)

            with torch.no_grad():
                _, feat_u = self.model(x_u)
                _, feat_te = self.model(x_te)
            self.optimizer_iw.zero_grad()
            iw_loss = iw_estimator_loss_auc(
                feat_tr=feat_u,
                feat_te=feat_te,
                iw_estimator=self.iw_estimator,
                alpha=self.alpha,
            )
            iw_loss.backward()
            self.optimizer_iw.step()

            self.optimizer_cls.zero_grad()
            p_p, feat_p = self.model(x_p)
            p_u, feat_u = self.model(x_u)
            p_te, _ = self.model(x_te)
            cls_loss = puauc_loss(
                p_p=p_p,
                p_u_tr=p_u,
                p_u_te=p_te,
                feat_p=feat_p,
                feat_u_tr=feat_u,
                iw_estimator=self.iw_estimator,
                beta=self.beta,
            )
            cls_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer_cls.step()


def run_one(cfg: ExpConfig, method: str, seed: int) -> dict:
    set_seed(seed)
    cfg.train.seed = seed
    cfg.train.log_prefix = f"{cfg.data.dataset}_{method}_seed{seed}"
    device = get_device(cfg.train.device)
    lp_loader, ul_loader, val_loader, test_loader = build_dataloaders(
        cfg, shift_mode=True, seed=seed
    )
    model = build_model(cfg)

    if method == "pulse":
        trainer = BaselineTrainer(
            model=model,
            labeled_pos_loader=lp_loader,
            unlabeled_loader=ul_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            cfg=cfg,
            device=device,
            baseline_type="pulse",
        )
    elif method == "pulda":
        trainer = PULDATrainer(model, lp_loader, ul_loader, val_loader, test_loader, cfg, device)
    elif method == "puauc":
        trainer = PUAUCTrainer(
            model,
            lp_loader,
            ul_loader,
            val_loader,
            test_loader,
            cfg,
            device,
            alpha=getattr(cfg.loss, "puauc_alpha", 0.1),
            beta=getattr(cfg.loss, "puauc_beta", 0.5),
        )
    elif method == "ours":
        trainer = PUTrainer(
            model=model,
            labeled_pos_loader=lp_loader,
            unlabeled_loader=ul_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            cfg=cfg,
            device=device,
            mode="nnpu_align",
        )
    elif method == "ours_kmm":
        trainer = PUTrainer(
            model=model,
            labeled_pos_loader=lp_loader,
            unlabeled_loader=ul_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            cfg=cfg,
            device=device,
            mode="nnpu_kmm",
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
    logger.info(
        "[DONE] %-6s | dataset=%s | seed=%d | AUC-ROC=%.4f AUC-PR=%.4f F1=%.4f "
        "Precision=%.4f Recall=%.4f",
        METHOD_LABELS[method],
        cfg.data.dataset.upper(),
        seed,
        result["auc_roc"],
        result["auc_pr"],
        result["f1"],
        result.get("precision", 0.0),
        result.get("recall", 0.0),
    )
    print(
        "[DONE] "
        f"{METHOD_LABELS[method]} | dataset={cfg.data.dataset.upper()} | seed={seed} | "
        f"AUC-ROC={result['auc_roc']:.4f} AUC-PR={result['auc_pr']:.4f} "
        f"F1={result['f1']:.4f} Precision={result.get('precision', 0.0):.4f} "
        f"Recall={result.get('recall', 0.0):.4f}",
        flush=True,
    )
    return result


def summarize(runs: list[dict]) -> dict:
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


def log_table(summary: dict, dataset: str, shift: str):
    logger.info("")
    logger.info("=" * 78)
    logger.info("SHIFT-AWARE RESULTS | dataset=%s | shift=%s", dataset.upper(), shift)
    logger.info("=" * 78)
    logger.info("%-12s %12s %12s %12s", "Method", "ROC-AUC", "PR-AUC", "F1")
    logger.info("-" * 78)
    for method in METHODS:
        if method not in summary:
            continue
        row = summary[method]
        logger.info(
            "%-12s %6.4f+-%5.4f %6.4f+-%5.4f %6.4f+-%5.4f",
            row["label"],
            row["auc_roc"]["mean"],
            row["auc_roc"]["std"],
            row["auc_pr"]["mean"],
            row["auc_pr"]["std"],
            row["f1"]["mean"],
            row["f1"]["std"],
        )
    logger.info("=" * 78)


def run_dataset(dataset: str, args) -> dict:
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


def save_json(obj: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    logger.info("Saved results to %s", path)


def main():
    global logger
    parser = argparse.ArgumentParser(description="Semantic PU shift-aware methods")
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
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Training epochs. Default: 60")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lambda_align", type=float, default=0.05)
    parser.add_argument("--tau_start", type=float, default=0.9)
    parser.add_argument("--tau_end", type=float, default=0.2)
    parser.add_argument("--align_ramp_epochs", type=int, default=25)
    parser.add_argument("--csca_gate_temperature", type=float, default=0.15,
                        help="Soft gate temperature for Ours CSCA weights")
    parser.add_argument("--csca_separation_margin", type=float, default=0.5,
                        help="Feature-mean separation margin inside Ours CSCA")
    parser.add_argument("--csca_separation_weight", type=float, default=0.02,
                        help="Weight of the U+/U- separation term inside Ours CSCA")
    parser.add_argument("--csca_min_active_ratio", type=float, default=0.02,
                        help="Skip Ours CSCA for a batch if too few soft-positive samples are active")
    parser.add_argument("--csca_max_active_ratio", type=float, default=None,
                        help="Cap Ours CSCA positive-alignment samples per U batch. Default: task prior")
    parser.add_argument("--kmm_weight_lr", type=float, default=1e-3,
                        help="Learning rate for the Ours positive KMM weight estimator")
    parser.add_argument("--kmm_var_reg", type=float, default=0.01,
                        help="Variance regularization for the Ours KMM weights")
    parser.add_argument("--kmm_weight_clip", type=float, default=5.0,
                        help="Maximum normalized positive KMM weight")
    parser.add_argument("--kmm_ema_decay", type=float, default=0.99,
                        help="EMA teacher decay for Ours soft-positive targets")
    parser.add_argument("--puauc_alpha", type=float, default=0.1,
                        help="PU-AUC relative density-ratio alpha from Eq. (21)/(23)")
    parser.add_argument("--puauc_beta", type=float, default=0.5,
                        help="PU-AUC interpolation beta from Eq. (20)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--eval_interval", type=int, default=2)
    parser.add_argument(
        "--selection_metric",
        choices=["auc_roc", "auc_pr", "balanced"],
        default="balanced",
        help="Validation metric used to save the best checkpoint. "
             "balanced = 0.4 * ROC-AUC + 0.6 * PR-AUC.",
    )
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    if args.seeds is None:
        args.seeds = [args.seed] if args.mode == "single" else [42, 123, 2024]

    get_logger("pu_ours", log_dir=os.path.join(args.output_dir, "logs"))
    datasets = ["mnist", "fmnist", "cifar10", "cifar100"] if args.mode == "full" else [args.dataset]

    all_results = {}
    for dataset in datasets:
        all_results[normalize_dataset_name(dataset)] = run_dataset(dataset, args)

    suffix = "full" if args.mode == "full" else normalize_dataset_name(args.dataset)
    out_path = os.path.join(args.output_dir, f"semantic_shift_aware_{suffix}_{args.shift}.json")
    save_json(all_results, out_path)


if __name__ == "__main__":
    main()
