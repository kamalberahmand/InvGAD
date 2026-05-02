"""
Graph encoders for InvGAD.

Implements GCN, GAT, and GraphSAGE backbones.  All encoders share the
same interface:

    forward(x, edge_index) -> Tensor of shape (N, out_dim)

so they are interchangeable inside :class:`models.invgad.InvGAD`.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class _BaseEncoder(nn.Module):
    """Common machinery for stacked GNN encoders."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        assert num_layers >= 1
        self.dropout = dropout
        self.num_layers = num_layers
        self.layers: nn.ModuleList = nn.ModuleList()
        self._build(in_dim, hidden_dim, out_dim)
        self.reset_parameters()

    def _build(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        raise NotImplementedError

    def reset_parameters(self) -> None:
        for m in self.layers:
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = x
        for i, conv in enumerate(self.layers):
            h = conv(h, edge_index)
            if i < self.num_layers - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h


class GCNEncoder(_BaseEncoder):
    def _build(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        if self.num_layers == 1:
            self.layers.append(GCNConv(in_dim, out_dim))
            return
        self.layers.append(GCNConv(in_dim, hidden_dim))
        for _ in range(self.num_layers - 2):
            self.layers.append(GCNConv(hidden_dim, hidden_dim))
        self.layers.append(GCNConv(hidden_dim, out_dim))


class GATEncoder(_BaseEncoder):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        heads: int = 4,
    ) -> None:
        self.heads = heads
        super().__init__(in_dim, hidden_dim, out_dim, num_layers, dropout)

    def _build(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        h = self.heads
        if self.num_layers == 1:
            self.layers.append(GATConv(in_dim, out_dim, heads=1, concat=False))
            return
        self.layers.append(GATConv(in_dim, hidden_dim, heads=h, concat=True))
        for _ in range(self.num_layers - 2):
            self.layers.append(
                GATConv(hidden_dim * h, hidden_dim, heads=h, concat=True)
            )
        self.layers.append(
            GATConv(hidden_dim * h, out_dim, heads=1, concat=False)
        )


class SAGEEncoder(_BaseEncoder):
    def _build(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        if self.num_layers == 1:
            self.layers.append(SAGEConv(in_dim, out_dim))
            return
        self.layers.append(SAGEConv(in_dim, hidden_dim))
        for _ in range(self.num_layers - 2):
            self.layers.append(SAGEConv(hidden_dim, hidden_dim))
        self.layers.append(SAGEConv(hidden_dim, out_dim))


_REGISTRY = {"gcn": GCNEncoder, "gat": GATEncoder, "sage": SAGEEncoder}


def build_encoder(
    name: str,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    num_layers: int = 2,
    dropout: float = 0.5,
    **kwargs,
) -> _BaseEncoder:
    name = name.lower()
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown encoder '{name}'.  Choose from {list(_REGISTRY)}."
        )
    return _REGISTRY[name](
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        num_layers=num_layers,
        dropout=dropout,
        **kwargs,
    )
