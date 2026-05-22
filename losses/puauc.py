"""
PU-AUC: Positive-unlabeled AUC maximization under covariate shift.

This module follows the ICML 2025 paper "Positive-unlabeled AUC
Maximization under Covariate Shift" as closely as the surrounding project
allows. The implemented classifier objective is Eq. (20): a weighted sum of
two importance-weighted sigmoid AUC risk estimators. The importance-weight
model is trained with the relative density-ratio objective in Eq. (23).

Notation used below:
  P_tr  : labeled positives sampled from the training/source distribution
  U_tr  : unlabeled marginal samples from the training/source distribution
  U_te  : unlabeled marginal samples from the test/target distribution
  r(x)  : relative density-ratio model, approximating w_alpha(x)
  s(x)  : real-valued score. The project model returns probabilities, so the
          loss converts them to logits before building pairwise risks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _score_from_probability(prob: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Recover an unconstrained score from the classifier probability output."""
    return torch.logit(prob.clamp(eps, 1.0 - eps))


class IWEstimatorForAUC(nn.Module):
    """
    Relative density-ratio estimator for PU-AUC.

    For alpha > 0, Eq. (21) implies r(x) in [0, 1 / alpha], so the output is
    scaled sigmoid. For alpha = 0, the ordinary ratio is unbounded and the
    paper uses softplus.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        alpha: float = 0.1,
        eps: float = 1e-6,
    ):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        out = self.net(feat).squeeze(-1)
        if self.alpha > 0.0:
            return torch.sigmoid(out) / max(self.alpha, self.eps)
        return F.softplus(out) + self.eps


def iw_estimator_loss_auc(
    feat_tr: torch.Tensor,
    feat_te: torch.Tensor,
    iw_estimator: IWEstimatorForAUC,
    alpha: float | None = None,
) -> torch.Tensor:
    """
    Empirical relative density-ratio loss from Eq. (23).

    Constants independent of r are omitted:
      J_hat(r) = E_te[alpha * r(x)^2 - 2r(x)]
               + (1 - alpha) * E_tr[r(x)^2].
    """
    alpha = iw_estimator.alpha if alpha is None else float(alpha)
    r_tr = iw_estimator(feat_tr.detach())
    r_te = iw_estimator(feat_te.detach())
    return (alpha * r_te.square() - 2.0 * r_te).mean() + (
        1.0 - alpha
    ) * r_tr.square().mean()


def puauc_risk_eq20(
    p_p_tr: torch.Tensor,
    p_u_tr: torch.Tensor,
    p_u_te: torch.Tensor,
    feat_p_tr: torch.Tensor,
    feat_u_tr: torch.Tensor,
    iw_estimator: IWEstimatorForAUC,
    beta: float = 0.5,
) -> torch.Tensor:
    """
    PU-AUC classifier risk from Eq. (20), dropping the constant and prior
    coefficient that do not affect optimization.

    f(x_p, x) = sigmoid(-s(x_p) + s(x)).
    """
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")

    s_p = _score_from_probability(p_p_tr)
    s_tr = _score_from_probability(p_u_tr)
    s_te = _score_from_probability(p_u_te)

    with torch.no_grad():
        w_p = iw_estimator(feat_p_tr)
        w_tr = iw_estimator(feat_u_tr)

    f_ptr = torch.sigmoid(-s_p[:, None] + s_tr[None, :])
    f_pte = torch.sigmoid(-s_p[:, None] + s_te[None, :])

    risk_1 = (w_p[:, None] * w_tr[None, :] * f_ptr).mean()
    risk_2 = (w_p[:, None] * f_pte).mean()
    return beta * risk_1 + (1.0 - beta) * risk_2


def puauc_loss(
    p_p: torch.Tensor,
    p_u_tr: torch.Tensor | None = None,
    p_u_te: torch.Tensor | None = None,
    feat_p: torch.Tensor | None = None,
    feat_u_tr: torch.Tensor | None = None,
    iw_estimator: IWEstimatorForAUC | None = None,
    beta: float = 0.5,
    **kwargs: object,
) -> torch.Tensor:
    """
    Backward-compatible wrapper for the paper-faithful Eq. (20) loss.

    Extra keyword arguments are accepted so older call sites that passed
    prior/lambda values fail softly while no longer affecting PU-AUC. If an
    older caller provides only one U batch, that batch is used for both U_tr
    and U_te as a degraded but runnable fallback.
    """
    if p_u_tr is None:
        p_u_tr = kwargs.get("p_u")
    if feat_u_tr is None:
        feat_u_tr = kwargs.get("feat_u")
    if p_u_te is None:
        p_u_te = p_u_tr
    if iw_estimator is None:
        raise ValueError("iw_estimator is required for PU-AUC")
    if p_u_tr is None or p_u_te is None or feat_p is None or feat_u_tr is None:
        raise ValueError("p_p, p_u_tr, p_u_te, feat_p, and feat_u_tr are required")

    return puauc_risk_eq20(
        p_p_tr=p_p,
        p_u_tr=p_u_tr,
        p_u_te=p_u_te,
        feat_p_tr=feat_p,
        feat_u_tr=feat_u_tr,
        iw_estimator=iw_estimator,
        beta=beta,
    )
