import numpy as np
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_recall_curve,
    auc, precision_score, recall_score
)


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5):
    """
    计算 AUC-ROC、AUC-PR、F1、Precision、Recall。
    """
    results = {}

    if len(np.unique(y_true)) < 2:
        results["auc_roc"] = float("nan")
    else:
        results["auc_roc"] = roc_auc_score(y_true, y_score)

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    results["auc_pr"] = auc(recall, precision)

    y_pred = (y_score >= threshold).astype(int)
    results["f1"]        = f1_score(y_true, y_pred, zero_division=0)
    results["precision"] = precision_score(y_true, y_pred, zero_division=0)
    results["recall"]    = recall_score(y_true, y_pred, zero_division=0)

    return results


def find_best_threshold_f1(y_true: np.ndarray, y_score: np.ndarray):
    """
    在PR曲线上找使F1最大的阈值。
    处理边界条件：thresholds为空、截断后为空。
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)

    if len(thresholds) == 0:
        return 0.5, 0.0

    p = precision[:-1]
    r = recall[:-1]

    if len(p) == 0:
        return 0.5, 0.0

    f1_scores = 2 * p * r / (p + r + 1e-8)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])
