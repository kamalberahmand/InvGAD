"""
Standalone evaluator for InvGAD.

Loads a checkpoint and a dataset, runs a forward pass, and prints
AUROC / AUPRC / Recall@K.  Used by `scripts/test.py`.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch_geometric.data import Data

from data.preprocess import precompute_spectral
from models.invgad import InvGAD
from utils.metrics import evaluate_all


@torch.no_grad()
def evaluate_model(
    model: InvGAD,
    data: Data,
    device: torch.device,
    spectral_K: int = 16,
    cache_dir: str = ".cache",
    cache_key: str = "graph",
    alpha: Optional[float] = None,
) -> dict:
    model.eval().to(device)
    data = data.to(device)
    spectral = precompute_spectral(
        data.cpu() if data.is_cuda else data,
        K=spectral_K, cache_dir=cache_dir, cache_key=cache_key,
    ).to(device)

    out = model(data.x, data.edge_index, spectral, sample_hard=False)
    s, s_ci, s_ai = model.anomaly_scores(out, alpha=alpha)

    y = data.y.detach().cpu().numpy()
    full = evaluate_all(y, s.detach().cpu().numpy())
    full["auroc_ci"] = float(
        evaluate_all(y, s_ci.detach().cpu().numpy())["auroc"]
    )
    full["auroc_ai"] = float(
        evaluate_all(y, s_ai.detach().cpu().numpy())["auroc"]
    )
    return full
