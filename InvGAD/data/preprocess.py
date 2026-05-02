"""
Spectral preprocessing utilities for InvGAD.

The community-invariant (CI) view of InvGAD relies on the bottom-K
eigenvectors of the symmetrically normalized graph Laplacian
\\(\\widehat L = I - D^{-1/2} A D^{-1/2}\\).  This module precomputes
those eigenvectors once per graph and caches them on disk.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from torch import Tensor
from torch_geometric.data import Data


def edge_index_to_adj(edge_index: Tensor, num_nodes: int) -> sp.csr_matrix:
    """Convert PyG edge_index to a symmetric sparse adjacency matrix."""
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    data = np.ones(src.shape[0], dtype=np.float32)
    adj = sp.coo_matrix(
        (data, (src, dst)), shape=(num_nodes, num_nodes), dtype=np.float32,
    )
    adj = adj.maximum(adj.T)            # symmetrize
    adj = adj - sp.diags(adj.diagonal())  # drop self-loops
    return adj.tocsr()


def normalized_laplacian(adj: sp.csr_matrix) -> sp.csr_matrix:
    """Return the symmetrically-normalized Laplacian
    L = I - D^{-1/2} A D^{-1/2}."""
    deg = np.asarray(adj.sum(axis=1)).flatten()
    d_inv_sqrt = np.power(np.maximum(deg, 1e-12), -0.5)
    D_inv_sqrt = sp.diags(d_inv_sqrt)
    n = adj.shape[0]
    norm_adj = D_inv_sqrt @ adj @ D_inv_sqrt
    return sp.eye(n, dtype=np.float32) - norm_adj


def bottom_k_eigvecs(
    laplacian: sp.csr_matrix, k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the K smallest eigenvalues and eigenvectors of the
    Laplacian.  Returns (eigvals[K], eigvecs[N, K]).
    """
    n = laplacian.shape[0]
    k = max(1, min(k, n - 2))
    # `which='SM'` is unstable; shift-invert is the standard remedy.
    try:
        vals, vecs = spla.eigsh(
            laplacian.astype(np.float64),
            k=k, sigma=0.0, which="LM",
        )
    except Exception:
        # Fallback: dense decomposition (small graphs only).
        dense = laplacian.toarray()
        vals_full, vecs_full = np.linalg.eigh(dense)
        vals, vecs = vals_full[:k], vecs_full[:, :k]
    order = np.argsort(vals)
    return vals[order].astype(np.float32), vecs[:, order].astype(np.float32)


def auto_k(num_nodes: int) -> int:
    """Default K = ceil(log2 N), capped to 64."""
    return min(64, max(8, int(math.ceil(math.log2(max(num_nodes, 2))))))


def precompute_spectral(
    data: Data,
    K: int | None = None,
    cache_dir: str | None = None,
    cache_key: str | None = None,
) -> Tensor:
    """Return the bottom-K Laplacian eigenvectors as a tensor (N, K).

    If `cache_dir` and `cache_key` are provided, the result is cached
    on disk and re-loaded across runs.
    """
    n = int(data.num_nodes)
    if K is None:
        K = auto_k(n)

    if cache_dir is not None and cache_key is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"{cache_key}_K{K}.pt")
        if os.path.isfile(cache_path):
            return torch.load(cache_path, map_location="cpu")

    adj = edge_index_to_adj(data.edge_index, n)
    L = normalized_laplacian(adj)
    _, vecs = bottom_k_eigvecs(L, K)
    out = torch.from_numpy(vecs).float()           # (N, K)

    if cache_dir is not None and cache_key is not None:
        torch.save(out, cache_path)
    return out
