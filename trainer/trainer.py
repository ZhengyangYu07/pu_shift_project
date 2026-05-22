"""
PU Learning 训练器 v4

修复记录：
  fix1: F1阈值不再在测试集上寻优，改为在验证集上找最优阈值，
        然后用该阈值在测试集上计算F1，避免评估泄漏。
  fix2: 验证集从训练集切分（非官方测试集），官方测试集仅做最终一次报告。
        （本文件不负责数据切分，由dataset.py保证，见build_dataloaders）
  fix3: labeled_pos_loader 的 drop_last 改为 False，
        并在训练循环中加保护，防止空batch导致挂起。
"""

import logging
import os
import time
from typing import Dict

import csv
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from losses.nnpu import nnpu_loss, weighted_nnpu_loss
from losses.alignment import (
    curriculum_soft_conditional_mmd_penalty,
    soft_weighted_mmd_penalty,
)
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


class PositiveWeightEstimator(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
        raw = F.softplus(self.net(feat).squeeze(-1)) + 1e-6
        weights = raw / (raw.mean() + 1e-8)
        if clip is not None and clip > 0:
            weights = weights.clamp(max=float(clip))
            weights = weights / (weights.mean() + 1e-8)
        return weights


def _ema_update(teacher: nn.Module, student: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for t_param, s_param in zip(teacher.parameters(), student.parameters()):
            t_param.data.mul_(decay).add_(s_param.data, alpha=1.0 - decay)
        for t_buf, s_buf in zip(teacher.buffers(), student.buffers()):
            t_buf.data.copy_(s_buf.data)


def _soft_positive_target_weights(
    probs: torch.Tensor,
    tau: float,
    gate_temperature: float,
    max_active_ratio: float,
) -> torch.Tensor:
    probs = probs.detach().clamp(0.0, 1.0)
    temp = max(float(gate_temperature), 1e-4)
    weights = probs * torch.sigmoid((probs - float(tau)) / temp)

    if max_active_ratio is not None and 0.0 < float(max_active_ratio) < 1.0:
        max_active = max(1, int(len(probs) * float(max_active_ratio)))
        if int((weights > 1e-8).sum().item()) > max_active:
            _, top_idx = torch.topk(probs, k=max_active, largest=True)
            capped = torch.zeros_like(weights)
            capped[top_idx] = weights[top_idx]
            weights = capped

    if float(weights.sum().item()) <= 1e-8:
        k = max(1, int(len(probs) * min(max(float(max_active_ratio or 0.1), 0.01), 1.0)))
        _, top_idx = torch.topk(probs, k=k, largest=True)
        weights = torch.zeros_like(probs)
        weights[top_idx] = probs[top_idx].clamp_min(1e-4)
    return weights


class PUTrainer:
    def __init__(
        self,
        model: nn.Module,
        labeled_pos_loader: DataLoader,
        unlabeled_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        cfg,
        device: torch.device,
        mode: str = "nnpu_align",
    ):
        self.model = model.to(device)
        self.labeled_pos_loader = labeled_pos_loader
        self.unlabeled_loader = unlabeled_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.cfg = cfg
        self.device = device
        self.mode = mode
        self.use_alignment = mode in {"nnpu_align", "nnpu_mmd"}
        self.use_kmm = mode == "nnpu_kmm"
        self.use_self_training = (mode == "nnpu_selftrain")

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )

        if cfg.train.scheduler == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg.train.epochs, eta_min=1e-6
            )
        else:
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=max(cfg.train.epochs // 3, 1),
                gamma=0.3,
            )

        if self.use_kmm:
            self.weight_estimator = PositiveWeightEstimator(
                feature_dim=cfg.model.feature_dim,
            ).to(device)
            self.weight_optimizer = optim.AdamW(
                self.weight_estimator.parameters(),
                lr=float(getattr(cfg.loss, "kmm_weight_lr", 1e-3)),
                weight_decay=cfg.train.weight_decay,
            )
            self.teacher_model = copy.deepcopy(self.model).to(device)
            self.teacher_model.eval()
            for param in self.teacher_model.parameters():
                param.requires_grad_(False)
        else:
            self.weight_estimator = None
            self.weight_optimizer = None
            self.teacher_model = None

        self.best_val_score = 0.0   # 用 AUC-ROC 选best checkpoint
        self.selection_metric = getattr(cfg.train, "selection_metric", "auc_roc")
        self.best_state = None
        # fix1: 验证集上找到的最优阈值，用于测试集F1计算
        self.best_threshold = 0.5

        self.history: Dict[str, list] = {
            "train_loss": [], "train_nnpu": [], "train_align": [],
            "val_auc_roc": [], "test_auc_roc": [], "test_auc_pr": [], "test_f1": [],
            "epoch": [], "tau": [], "n_active": []
        }

        os.makedirs(cfg.train.output_dir, exist_ok=True)
        self.ckpt_path = os.path.join(cfg.train.output_dir, f"checkpoints/{mode}_best.pt")
        os.makedirs(os.path.dirname(self.ckpt_path), exist_ok=True)

        # 日志路径（供 fig3 / fig4 绘图脚本使用）
        log_dir = os.path.join(cfg.train.output_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_prefix = getattr(cfg.train, "log_prefix", mode)
        self.train_log_path = os.path.join(log_dir, f"{log_prefix}_train_log.csv")
        self.bw_log_path    = os.path.join(log_dir, f"{log_prefix}_bandwidth_log.csv")
        self._sigma_prev    = float(getattr(model.rff, "bandwidth", 1.0))
        # 写表头（覆盖已有文件）
        with open(self.train_log_path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "auc_roc", "n_active", "n_active_ratio",
                 "tau_t", "lambda_t", "train_loss", "train_nnpu", "train_align"]
            )
        with open(self.bw_log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "sigma_t", "sigma_prev"])

    def train(self) -> Dict:
        logger.info(f"[{self.mode.upper()}] Starting training for {self.cfg.train.epochs} epochs")
        logger.info("[%s] Checkpoint selection metric: %s", self.mode.upper(), self.selection_metric)
        if self.mode == "nnpu_align":
            logger.info(
                "[NNPU_ALIGN] CSCA enabled: lambda_align=%.4f ramp_epochs=%d "
                "gate_temp=%.3f sep_margin=%.3f sep_weight=%.3f min_active_ratio=%.3f",
                float(self.cfg.loss.lambda_align),
                int(getattr(self.cfg.loss, "align_ramp_epochs", 10)),
                float(getattr(self.cfg.loss, "csca_gate_temperature", 0.15)),
                float(getattr(self.cfg.loss, "csca_separation_margin", 0.5)),
                float(getattr(self.cfg.loss, "csca_separation_weight", 0.02)),
                float(getattr(self.cfg.loss, "csca_min_active_ratio", 0.02)),
            )
        if self.mode == "nnpu_kmm":
            logger.info(
                "[NNPU_KMM] Soft-positive KMM enabled: warmup=%d clip=%.2f "
                "var_reg=%.4f ema_decay=%.3f max_active_ratio=%.3f",
                int(self.cfg.train.warmup_epochs),
                float(getattr(self.cfg.loss, "kmm_weight_clip", 5.0)),
                float(getattr(self.cfg.loss, "kmm_var_reg", 0.01)),
                float(getattr(self.cfg.loss, "kmm_ema_decay", 0.99)),
                float(getattr(self.cfg.loss, "csca_max_active_ratio", self.cfg.loss.prior)),
            )

        for epoch in range(1, self.cfg.train.epochs + 1):
            t0 = time.time()
            train_metrics = self._train_one_epoch(epoch)
            self.scheduler.step()

            if epoch % self.cfg.train.eval_interval == 0 or epoch == self.cfg.train.epochs:
                # 验证集评估：用于选best checkpoint + 寻优阈值
                val_metrics, val_threshold = self._evaluate_with_threshold(self.val_loader)
                elapsed = time.time() - t0

                logger.info(
                    f"Epoch [{epoch:3d}/{self.cfg.train.epochs}] "
                    f"loss={train_metrics['loss']:.4f} "
                    f"nnpu={train_metrics['nnpu']:.4f} "
                    f"align={train_metrics['align']:.4f} "
                    f"τ={train_metrics['tau']:.3f} "
                    f"active={train_metrics['n_active']} "
                    f"| Val AUC={val_metrics['auc_roc']:.4f} "
                    f"Val PR={val_metrics['auc_pr']:.4f} "
                    f"thresh={val_threshold:.3f} "
                    f"({elapsed:.1f}s)"
                )

                self.history["epoch"].append(epoch)
                self.history["train_loss"].append(train_metrics["loss"])
                self.history["train_nnpu"].append(train_metrics["nnpu"])
                self.history["train_align"].append(train_metrics["align"])
                self.history["tau"].append(train_metrics["tau"])
                self.history["n_active"].append(train_metrics["n_active"])
                self.history["val_auc_roc"].append(val_metrics["auc_roc"])

                # --- fig3/fig4 CSV 日志 ---
                num_unlabeled = len(self.unlabeled_loader.dataset)
                n_active_ratio = (train_metrics["n_active"] / num_unlabeled
                                  if num_unlabeled > 0 else 0.0)
                # lambda_t: 复现 trainer 里的 ramp 计算
                align_ramp = getattr(self.cfg.loss, "align_ramp_epochs", 10)
                epochs_since_wu = epoch - self.cfg.train.warmup_epochs
                ramp = min(epochs_since_wu / align_ramp, 1.0) if epochs_since_wu > 0 and align_ramp > 0 else (1.0 if epochs_since_wu > 0 else 0.0)
                lambda_t = self.cfg.loss.lambda_align * ramp

                with open(self.train_log_path, "a", newline="") as _f:
                    csv.writer(_f).writerow([
                        epoch,
                        round(val_metrics["auc_roc"], 6),
                        train_metrics["n_active"],
                        round(n_active_ratio, 6),
                        round(train_metrics["tau"], 6),
                        round(lambda_t, 6),
                        round(train_metrics["loss"], 6),
                        round(train_metrics["nnpu"], 6),
                        round(train_metrics["align"], 6),
                    ])

                # 带宽日志
                sigma_now = float(getattr(self.model.rff, "bandwidth", 1.0))
                with open(self.bw_log_path, "a", newline="") as _f:
                    csv.writer(_f).writerow([epoch, round(sigma_now, 6),
                                             round(self._sigma_prev, 6)])
                self._sigma_prev = sigma_now
                # --- 日志结束 ---

                # best checkpoint 由验证集 selection_metric 决定
                selection_score = _selection_score(val_metrics, self.selection_metric)
                if self.cfg.train.save_best and selection_score > self.best_val_score:
                    self.best_val_score = selection_score
                    self.best_threshold = val_threshold
                    self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    torch.save(
                        {"state_dict": self.best_state, "epoch": epoch,
                         "val_selection_score": self.best_val_score,
                         "selection_metric": self.selection_metric,
                         "threshold": self.best_threshold},
                        self.ckpt_path,
                    )

        logger.info(f"[{self.mode.upper()}] Best Val {self.selection_metric}: {self.best_val_score:.4f}, "
                    f"threshold: {self.best_threshold:.3f}")

        # 恢复最佳权重
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        # fix1: 测试集用验证集上找到的阈值计算F1，不在测试集上再寻优
        final_metrics = self._evaluate(self.test_loader, threshold=self.best_threshold)
        logger.info(
            f"[{self.mode.upper()}] Test AUC-ROC={final_metrics['auc_roc']:.4f} "
            f"AUC-PR={final_metrics['auc_pr']:.4f} F1={final_metrics['f1']:.4f} "
            f"(threshold from val={self.best_threshold:.3f})"
        )

        self.history["test_auc_roc"].append(final_metrics["auc_roc"])
        self.history["test_auc_pr"].append(final_metrics["auc_pr"])
        self.history["test_f1"].append(final_metrics["f1"])

        final_metrics["mode"] = self.mode
        final_metrics["selection_metric"] = self.selection_metric
        final_metrics["best_val_score"] = self.best_val_score
        return final_metrics

    def _train_one_epoch(self, epoch: int) -> Dict:
        self.model.train()
        total_loss = total_nnpu = total_align = 0.0
        total_tau = 0.0
        total_active = 0
        n_steps = 0

        pos_iter = _infinite_loader(self.labeled_pos_loader)

        for x_u, _ in self.unlabeled_loader:
            # fix3: 跳过空batch（drop_last=False时最后一个batch可能很小但不为空；
            #        此处额外保护，防止极端情况）
            x_p, _ = next(pos_iter)
            if x_p.size(0) == 0 or x_u.size(0) == 0:
                continue

            x_p = x_p.to(self.device, non_blocking=True)
            x_u = x_u.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            p_p, feat_p = self.model(x_p)
            p_u, feat_u = self.model(x_u)

            loss_align = torch.tensor(0.0, device=self.device)
            tau_t = 0.0
            n_active = 0
            pos_weights = None

            if self.use_kmm and epoch > self.cfg.train.warmup_epochs:
                pos_weights, loss_align, tau_t, n_active = self._kmm_weight_step(
                    feat_p=feat_p,
                    feat_u=feat_u,
                    x_u=x_u,
                    epoch=epoch,
                )
                kmm_ramp_epochs = max(int(getattr(self.cfg.loss, "align_ramp_epochs", 10)), 1)
                kmm_ramp = min(
                    float(epoch - self.cfg.train.warmup_epochs) / kmm_ramp_epochs,
                    1.0,
                )
                pos_weights = 1.0 + kmm_ramp * (pos_weights - 1.0)

            if pos_weights is None:
                loss_nnpu = nnpu_loss(p_p, p_u, prior=self.cfg.loss.prior)
            else:
                loss_nnpu = weighted_nnpu_loss(
                    p_p=p_p,
                    p_u=p_u,
                    prior=self.cfg.loss.prior,
                    pos_weights=pos_weights,
                )

            if self.use_alignment and epoch > self.cfg.train.warmup_epochs:
                rff = self.model.rff
                if self.mode == "nnpu_mmd":
                    loss_align = soft_weighted_mmd_penalty(
                        feat_p=feat_p,
                        feat_u=feat_u,
                        p_u=torch.ones_like(p_u),
                        rff_module=rff,
                        stop_gradient_weight=True,
                    )
                    n_active = len(p_u)
                elif self.cfg.loss.use_curriculum:
                    loss_align, tau_t, n_active = curriculum_soft_conditional_mmd_penalty(
                        feat_p=feat_p,
                        feat_u=feat_u,
                        p_u=p_u,
                        rff_module=rff,
                        epoch=epoch,
                        total_epochs=self.cfg.train.epochs,
                        warmup_epochs=self.cfg.train.warmup_epochs,
                        tau_start=self.cfg.loss.tau_start,
                        tau_end=self.cfg.loss.tau_end,
                        gate_temperature=getattr(self.cfg.loss, "csca_gate_temperature", 0.05),
                        separation_margin=getattr(self.cfg.loss, "csca_separation_margin", 0.5),
                        separation_weight=getattr(self.cfg.loss, "csca_separation_weight", 0.1),
                        min_active_ratio=getattr(self.cfg.loss, "csca_min_active_ratio", 0.02),
                        max_active_ratio=getattr(
                            self.cfg.loss,
                            "csca_max_active_ratio",
                            getattr(self.cfg.loss, "prior", None),
                        ),
                        stop_gradient_weight=self.cfg.loss.stop_gradient_weight,
                        p_p=p_p,
                        use_shift_correction=getattr(self.cfg.loss, 'use_shift_correction', True),
                        shift_correction_temp=getattr(self.cfg.loss, 'shift_correction_temp', 2.0),
                        use_adaptive_bandwidth=getattr(self.cfg.loss, 'use_adaptive_bandwidth', True),
                    )
                else:
                    loss_align = soft_weighted_mmd_penalty(
                        feat_p=feat_p,
                        feat_u=feat_u,
                        p_u=p_u,
                        rff_module=rff,
                        stop_gradient_weight=self.cfg.loss.stop_gradient_weight,
                    )
                    n_active = len(p_u)

            # lambda 线性 warm-up：在 warmup 结束后的前 10 个 epoch 内从 0 逐渐升到目标值，
            # 避免对齐损失在分类器还不稳定时突然以全强度介入（改善 CIFAR 早期震荡）
            align_ramp_epochs = getattr(self.cfg.loss, 'align_ramp_epochs', 10)
            epochs_since_warmup = epoch - self.cfg.train.warmup_epochs
            if epochs_since_warmup > 0 and align_ramp_epochs > 0:
                ramp = min(float(epochs_since_warmup) / align_ramp_epochs, 1.0)
            else:
                ramp = 1.0
            effective_lambda = self.cfg.loss.lambda_align * ramp

            loss_self = torch.tensor(0.0, device=self.device)
            if self.use_self_training and epoch > self.cfg.train.warmup_epochs:
                tau = getattr(self.cfg.loss, "self_train_tau", getattr(self.cfg.loss, "tau_start", 0.9))
                mask = p_u.detach() > tau
                if mask.any():
                    loss_self = F.binary_cross_entropy(
                        p_u[mask], torch.ones_like(p_u[mask]), reduction="mean"
                    )

            lambda_mmd = getattr(self.cfg.loss, "lambda_mmd", self.cfg.loss.lambda_align)
            lambda_self = getattr(self.cfg.loss, "lambda_self", 0.5)
            if self.mode == "nnpu_mmd":
                loss = loss_nnpu + lambda_mmd * loss_align
            elif self.mode == "nnpu_kmm":
                loss = loss_nnpu + lambda_self * loss_self
            else:
                loss = (
                    loss_nnpu
                    + effective_lambda * loss_align
                    + lambda_self * loss_self
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            if self.use_kmm:
                _ema_update(
                    self.teacher_model,
                    self.model,
                    decay=float(getattr(self.cfg.loss, "kmm_ema_decay", 0.99)),
                )

            total_loss += loss.item()
            total_nnpu += loss_nnpu.item()
            total_align += loss_align.item()
            total_tau += tau_t
            total_active += n_active
            n_steps += 1

        # fix3: 防止n_steps=0时除零（极端情况：unlabeled_loader为空）
        if n_steps == 0:
            logger.warning("No training steps executed this epoch!")
            return {"loss": 0., "nnpu": 0., "align": 0., "tau": 0., "n_active": 0}

        return {
            "loss": total_loss / n_steps,
            "nnpu": total_nnpu / n_steps,
            "align": total_align / n_steps,
            "tau": total_tau / n_steps,
            "n_active": total_active // n_steps,
        }

    def _kmm_weight_step(
        self,
        feat_p: torch.Tensor,
        feat_u: torch.Tensor,
        x_u: torch.Tensor,
        epoch: int,
    ):
        effective_epochs = max(self.cfg.train.epochs - self.cfg.train.warmup_epochs, 1)
        progress = min(
            max(epoch - self.cfg.train.warmup_epochs, 0) / effective_epochs,
            1.0,
        )
        tau_t = self.cfg.loss.tau_start - (
            self.cfg.loss.tau_start - self.cfg.loss.tau_end
        ) * progress

        self.weight_estimator.train()
        self.teacher_model.eval()
        with torch.no_grad():
            p_u_teacher, _ = self.teacher_model(x_u)
            target_weights = _soft_positive_target_weights(
                probs=p_u_teacher,
                tau=tau_t,
                gate_temperature=getattr(self.cfg.loss, "csca_gate_temperature", 0.15),
                max_active_ratio=getattr(
                    self.cfg.loss,
                    "csca_max_active_ratio",
                    getattr(self.cfg.loss, "prior", 0.5),
                ),
            )
            phi_p = self.model.rff(feat_p.detach()).detach()
            phi_u = self.model.rff(feat_u.detach()).detach()
            mean_u_pos = (target_weights.unsqueeze(1) * phi_u).sum(dim=0) / (
                target_weights.sum() + 1e-8
            )

        self.weight_optimizer.zero_grad()
        pos_weights = self.weight_estimator(
            feat_p.detach(),
            clip=float(getattr(self.cfg.loss, "kmm_weight_clip", 5.0)),
        )
        mean_p = (pos_weights.unsqueeze(1) * phi_p).mean(dim=0)
        mmd_loss = (mean_p - mean_u_pos).square().sum()
        var_loss = (pos_weights - 1.0).square().mean()
        kmm_loss = mmd_loss + float(getattr(self.cfg.loss, "kmm_var_reg", 0.01)) * var_loss
        kmm_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.weight_estimator.parameters(), max_norm=5.0)
        self.weight_optimizer.step()

        with torch.no_grad():
            pos_weights = self.weight_estimator(
                feat_p.detach(),
                clip=float(getattr(self.cfg.loss, "kmm_weight_clip", 5.0)),
            )

        n_active = int((target_weights > 1e-8).sum().item())
        return pos_weights.detach(), kmm_loss.detach(), float(tau_t), n_active

    @torch.no_grad()
    def _evaluate_with_threshold(self, loader: DataLoader):
        """
        在 loader 上评估，同时用PR曲线寻找最优F1阈值。
        返回 (metrics_dict, best_threshold)。
        fix1: 仅在验证集上调用此函数。
        """
        self.model.eval()
        all_probs, all_labels = [], []
        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            prob, _ = self.model(x)
            all_probs.append(prob.cpu().numpy())
            all_labels.append(y.numpy())

        y_score = np.concatenate(all_probs)
        y_true = np.concatenate(all_labels)

        best_thresh, _ = find_best_threshold_f1(y_true, y_score)
        metrics = compute_metrics(y_true, y_score, threshold=best_thresh)
        return metrics, float(best_thresh)

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader, threshold: float = 0.5) -> Dict:
        """
        在 loader 上评估，使用给定阈值计算F1。
        fix1: 测试集调用此函数，阈值来自验证集，不在测试集上重新寻优。
        """
        self.model.eval()
        all_probs, all_labels = [], []
        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            prob, _ = self.model(x)
            all_probs.append(prob.cpu().numpy())
            all_labels.append(y.numpy())

        y_score = np.concatenate(all_probs)
        y_true = np.concatenate(all_labels)
        return compute_metrics(y_true, y_score, threshold=threshold)


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch
