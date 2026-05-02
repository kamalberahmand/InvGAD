"""
Dataset loaders for InvGAD.

Supports:
  - Citation networks (Cora, Citeseer, PubMed) via PyTorch Geometric,
    with synthetic anomalies injected following the DOMINANT protocol
    of Ding et al. (SDM 2019): structural anomalies (dense subgraphs),
    attribute anomalies (feature perturbation), and combined.
  - Real-world graph anomaly benchmarks (YelpChi, Amazon, Reddit,
    Elliptic, DGraph-Fin, DARPA-TC E3) loaded from local .pt files
    in the format used by GADBench / BOND.

Returns a torch_geometric.data.Data object with attributes:
  - x:           node features  (N, F)
  - edge_index:  graph edges    (2, E)
  - y:           anomaly labels (N,) with values in {0, 1}; 1 = anomaly
  - num_nodes
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid


# ---------------------------------------------------------------------------
# Synthetic anomaly injection (DOMINANT protocol, Ding et al. SDM 2019)
# ---------------------------------------------------------------------------

def _inject_structural_anomalies(
    edge_index: Tensor,
    num_nodes: int,
    n_clique: int,
    clique_size: int,
    rng: np.random.Generator,
) -> Tuple[Tensor, np.ndarray]:
    """Plant `n_clique` cliques of size `clique_size`.  Nodes inside the
    cliques are flagged as structural anomalies.
    """
    edges = edge_index.t().tolist()
    edge_set = set(map(tuple, edges))
    anomaly_nodes: list[int] = []

    available = list(range(num_nodes))
    rng.shuffle(available)
    cursor = 0
    for _ in range(n_clique):
        if cursor + clique_size > len(available):
            break
        members = available[cursor:cursor + clique_size]
        cursor += clique_size
        anomaly_nodes.extend(members)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                u, v = members[i], members[j]
                if (u, v) not in edge_set:
                    edge_set.add((u, v))
                    edge_set.add((v, u))

    new_edges = torch.tensor(list(edge_set), dtype=torch.long).t().contiguous()
    return new_edges, np.asarray(anomaly_nodes, dtype=np.int64)


def _inject_attribute_anomalies(
    x: Tensor,
    num_nodes: int,
    n_attr: int,
    k_candidates: int,
    rng: np.random.Generator,
    exclude: np.ndarray,
) -> Tuple[Tensor, np.ndarray]:
    """For each anomaly candidate, pick the most-distant node among
    `k_candidates` random samples and replace its features.  This is the
    standard DOMINANT attribute-perturbation protocol.
    """
    x_new = x.clone()
    available = np.array([n for n in range(num_nodes) if n not in set(exclude)])
    rng.shuffle(available)
    chosen = available[:n_attr]

    for v in chosen:
        cand = rng.choice(num_nodes, size=k_candidates, replace=False)
        dists = torch.norm(x[cand] - x[v], dim=1)
        u = cand[int(torch.argmax(dists).item())]
        x_new[v] = x[u]

    return x_new, np.asarray(chosen, dtype=np.int64)


def inject_dominant_anomalies(
    data: Data,
    p_struct: float = 0.05,
    p_attr: float = 0.05,
    clique_size: int = 15,
    k_candidates: int = 50,
    seed: int = 0,
) -> Data:
    """Apply the DOMINANT injection protocol.

    `p_struct` fraction of nodes become structural anomalies (clique
    members), `p_attr` become attribute anomalies, and any node that
    receives both perturbations is labelled `combined`.  All flagged
    nodes are returned with label `1` in `data.y`.
    """
    rng = np.random.default_rng(seed)
    n = int(data.num_nodes)

    n_struct = max(1, int(round(p_struct * n)))
    n_clique = max(1, n_struct // clique_size)
    n_attr = max(1, int(round(p_attr * n)))

    edge_index, struct_nodes = _inject_structural_anomalies(
        data.edge_index, n, n_clique, clique_size, rng,
    )
    x_new, attr_nodes = _inject_attribute_anomalies(
        data.x, n, n_attr, k_candidates, rng, struct_nodes,
    )

    y = torch.zeros(n, dtype=torch.long)
    y[torch.from_numpy(struct_nodes)] = 1
    y[torch.from_numpy(attr_nodes)] = 1

    out = Data(x=x_new, edge_index=edge_index, y=y, num_nodes=n)
    out.struct_nodes = torch.from_numpy(struct_nodes)
    out.attr_nodes = torch.from_numpy(attr_nodes)
    return out


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _normalize_features(x: Tensor) -> Tensor:
    """Row-normalize features to unit ell_2."""
    norm = torch.linalg.norm(x, dim=1, keepdim=True).clamp(min=1e-8)
    return x / norm


def load_planetoid(
    name: str,
    root: str = "./datasets",
    inject: bool = True,
    p_struct: float = 0.05,
    p_attr: float = 0.05,
    seed: int = 0,
) -> Data:
    """Load a Planetoid dataset (`Cora`, `Citeseer`, `PubMed`).

    If `inject=True`, synthetic anomalies are added under the DOMINANT
    protocol; otherwise the dataset is returned with `y` all zeros.
    """
    assert name in {"Cora", "Citeseer", "PubMed"}
    Path(root).mkdir(parents=True, exist_ok=True)
    ds = Planetoid(root=root, name=name)
    data = ds[0]
    data.x = _normalize_features(data.x)
    if inject:
        return inject_dominant_anomalies(
            data, p_struct=p_struct, p_attr=p_attr, seed=seed,
        )
    data.y = torch.zeros(data.num_nodes, dtype=torch.long)
    return data


def load_realworld(
    name: str,
    root: str = "./datasets",
) -> Data:
    """Load a real-world GAD benchmark from a `.pt` file.

    The repository expects each benchmark to be packaged as a single
    `torch.save` dict with keys:

        x:           node features tensor (N, F)
        edge_index:  edge tensor (2, E)
        y:           anomaly labels (N,)

    See README for download links.  Following GADBench / BOND, dataset
    names should be lowercase, e.g. `yelpchi`, `amazon`, `elliptic`.
    """
    path = os.path.join(root, f"{name.lower()}.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Real-world dataset not found at {path}.  "
            f"Please download as instructed in the README."
        )
    blob = torch.load(path, map_location="cpu")
    x = blob["x"].float()
    x = _normalize_features(x)
    edge_index = blob["edge_index"].long()
    y = blob["y"].long()
    return Data(x=x, edge_index=edge_index, y=y, num_nodes=x.size(0))


def load_dataset(name: str, **kwargs) -> Data:
    """Unified loader.  Returns a `torch_geometric.data.Data` object.

    Parameters
    ----------
    name : str
        Dataset name.  Case-insensitive.
    """
    name_norm = name.strip()
    planetoid = {"cora": "Cora", "citeseer": "Citeseer", "pubmed": "PubMed"}
    key = name_norm.lower()
    if key in planetoid:
        return load_planetoid(planetoid[key], **kwargs)
    return load_realworld(name_norm, **kwargs)
