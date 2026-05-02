"""
Evaluation metrics for graph anomaly detection.

All metrics are computed in an unsupervised-evaluation manner: the
returned score is a ranking, and ground-truth labels are only used at
test time to compute AUROC / AUPRC / Recall@K.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor


def to_numpy(x):
    if isinstance(x, Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def auroc(y_true, y_score) -> float:
    y_true = to_numpy(y_true).astype(int)
    y_score = to_numpy(y_score).astype(float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def auprc(y_true, y_score) -> float:
    y_true = to_numpy(y_true).astype(int)
    y_score = to_numpy(y_score).astype(float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def recall_at_k(y_true, y_score, k: int | None = None) -> float:
    """Recall at top-K predictions.  If `k` is None, K is set to the
    number of true anomalies in the test set, matching Section 6.1.3.
    """
    y_true = to_numpy(y_true).astype(int)
    y_score = to_numpy(y_score).astype(float)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return float("nan")
    if k is None:
        k = n_pos
    k = min(k, len(y_score))
    order = np.argsort(-y_score)[:k]
    return float(y_true[order].sum() / n_pos)


def evaluate_all(y_true, y_score, ks=(50, 100, 200, 500)) -> dict:
    out = {
        "auroc": auroc(y_true, y_score),
        "auprc": auprc(y_true, y_score),
        "recall@K": recall_at_k(y_true, y_score, k=None),
    }
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(y_true, y_score, k=k)
    return out
