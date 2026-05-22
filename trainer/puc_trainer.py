"""
PUc 方法训练器（Sakai & Shimizu, AAAI 2019）

与 PUTrainer 接口一致，额外维护一个重要性权重估计器，
交替训练：每步先更新估计器，再更新分类器。
"""

import logging
import os
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from losses.puc import puc_loss, iw_estimator_loss, ImportanceWeightEstimator
from utils.metrics import compute_metrics, find_best_threshold_f1

logger = logging.getLogger(__name__)


def _selection_score(metrics: Dict, selection_metric: str) -> float:
    if selection_metric == "auc_roc":
        return float(metrics["auc_roc"])
    if selection_metric == "auc_pr":
        return float(metrics["auc_pr"])
    if selection_metric == "balanced":
        return 0.4 * float(metrics["auc_roc"]) + 0.6 * float(metrics["auc_pr"])
    raise ValueError(f"Unknown selection_metric: {selection_metric}")


class PUcTrainer:
    def __init__(
        self,
        model: nn.Module,
        labeled_pos_loader: DataLoader,
        unlabeled_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        cfg,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.labeled_pos_loader = labeled_pos_loader
        self.unlabeled_loader   = unlabeled_loader
        self.val_loader         = val_loader
        self.test_loader        = test_loader
        self.cfg    = cfg
        self.device = device

        # 重要性权重估计器
        self.iw_estimator = ImportanceWeightEstimator(
            feature_dim=cfg.model.feature_dim
        ).to(device)

        # 两个优化器
        self.optimizer_cls = optim.AdamW(
            model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )
        self.optimizer_iw = optim.Adam(
            self.iw_estimator.parameters(), lr=cfg.train.lr * 2
        )

        if cfg.train.scheduler == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer_cls, T_max=cfg.train.epochs, eta_min=1e-6
            )
        else:
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer_cls,
                step_size=max(cfg.train.epochs // 3, 1),
                gamma=0.3,
            )

        self.best_val_score = 0.0
        self.selection_metric = getattr(cfg.train, "selection_metric", "auc_roc")
        self.best_threshold = 0.5
        self.best_state     = None

        os.makedirs(cfg.train.output_dir, exist_ok=True)
        self.ckpt_path = os.path.join(cfg.train.output_dir, "checkpoints/puc_best.pt")
        os.makedirs(os.path.dirname(self.ckpt_path), exist_ok=True)

    def train(self) -> Dict:
        logger.info(f"[PUC] Training for {self.cfg.train.epochs} epochs")
        logger.info("[PUC] Checkpoint selection metric: %s", self.selection_metric)

        for epoch in range(1, self.cfg.train.epochs + 1):
            self._train_one_epoch(epoch)
            self.scheduler.step()

            if epoch % self.cfg.train.eval_interval == 0 or epoch == self.cfg.train.epochs:
                val_metrics, val_threshold = self._evaluate_with_threshold(self.val_loader)
                logger.info(f"Epoch [{epoch:3d}] Val AUC-ROC={val_metrics['auc_roc']:.4f}")

                selection_score = _selection_score(val_metrics, self.selection_metric)
                if selection_score > self.best_val_score:
                    self.best_val_score = selection_score
                    self.best_threshold = val_threshold
                    self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    torch.save({"state_dict": self.best_state, "epoch": epoch}, self.ckpt_path)

        logger.info(f"[PUC] Best Val {self.selection_metric}: {self.best_val_score:.4f}")

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        final_metrics = self._evaluate(self.test_loader, threshold=self.best_threshold)
        logger.info(
            f"[PUC] Test AUC-ROC={final_metrics['auc_roc']:.4f} "
            f"AUC-PR={final_metrics['auc_pr']:.4f} F1={final_metrics['f1']:.4f}"
        )
        final_metrics["mode"] = "puc"
        final_metrics["selection_metric"] = self.selection_metric
        final_metrics["best_val_score"] = self.best_val_score
        return final_metrics

    def _train_one_epoch(self, epoch: int):
        self.model.train()
        self.iw_estimator.train()
        pos_iter = _infinite_loader(self.labeled_pos_loader)

        for x_u, _ in self.unlabeled_loader:
            x_p, _ = next(pos_iter)
            if x_p.size(0) == 0 or x_u.size(0) == 0:
                continue

            x_p = x_p.to(self.device, non_blocking=True)
            x_u = x_u.to(self.device, non_blocking=True)

            # 获取特征（stop grad，不影响分类器）
            with torch.no_grad():
                _, feat_p = self.model(x_p)
                _, feat_u = self.model(x_u)

            # Step 1: 更新重要性权重估计器
            self.optimizer_iw.zero_grad()
            loss_iw = iw_estimator_loss(feat_p, feat_u, self.iw_estimator)
            loss_iw.backward()
            self.optimizer_iw.step()

            # Step 2: 更新分类器（用估计的权重）
            self.optimizer_cls.zero_grad()
            p_p, feat_p2 = self.model(x_p)
            p_u, feat_u2 = self.model(x_u)
            loss_cls = puc_loss(
                p_p, feat_p2, p_u, feat_u2,
                prior=self.cfg.loss.prior,
                iw_estimator=self.iw_estimator,
            )
            loss_cls.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer_cls.step()

    @torch.no_grad()
    def _evaluate_with_threshold(self, loader):
        self.model.eval()
        all_probs, all_labels = [], []
        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            prob, _ = self.model(x)
            all_probs.append(prob.cpu().numpy())
            all_labels.append(y.numpy())
        y_score = np.concatenate(all_probs)
        y_true  = np.concatenate(all_labels)
        best_thresh, _ = find_best_threshold_f1(y_true, y_score)
        return compute_metrics(y_true, y_score, threshold=best_thresh), float(best_thresh)

    @torch.no_grad()
    def _evaluate(self, loader, threshold=0.5):
        self.model.eval()
        all_probs, all_labels = [], []
        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            prob, _ = self.model(x)
            all_probs.append(prob.cpu().numpy())
            all_labels.append(y.numpy())
        y_score = np.concatenate(all_probs)
        y_true  = np.concatenate(all_labels)
        return compute_metrics(y_true, y_score, threshold=threshold)


def _infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch
