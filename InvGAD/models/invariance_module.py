"""
Adaptive view generators for InvGAD.

Implements the two complementary invariance modules from the paper:

* :class:`CommunityInvariantView`  — a learnable Bernoulli edge-sampling
  distribution conditioned on spectral features of the bottom-K
  Laplacian eigenspace.  Edges that are uninformative for community
  membership are dropped with high probability; edges that are
  community-defining are retained.

* :class:`AttributeInvariantView` — a learnable Bernoulli feature-mask
  distribution conditioned on attribute importance, which masks out
  features whose values are non-discriminative for normality.

Both modules use the Gumbel-sigmoid relaxation so gradients flow back
through the discrete sampling, and both expose their per-edge / per-
feature retention probabilities so the regularizers in
:mod:`models.invgad` can implement Eqs.~(13) of the paper.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Gumbel-sigmoid utility
# ---------------------------------------------------------------------------

def gumbel_sigmoid(
    logits: Tensor,
    tau: float = 1.0,
    hard: bool = False,
    eps: float = 1e-10,
) -> Tensor:
    """Differentiable Bernoulli relaxation.

    Returns a tensor with the same shape as `logits` with values in
    (0,1); if `hard=True`, the forward pass is rounded to {0,1} while
    gradients still flow through the soft sample (straight-through).
    """
    if logits.requires_grad:
        u1 = torch.rand_like(logits).clamp_(eps, 1.0 - eps)
        u2 = torch.rand_like(logits).clamp_(eps, 1.0 - eps)
        noise = torch.log(u1) - torch.log(u2)
    else:
        noise = torch.zeros_like(logits)
    soft = torch.sigmoid((logits + noise) / tau)
    if not hard:
        return soft
    hard_sample = (soft > 0.5).float()
    return hard_sample + (soft - soft.detach())


# ---------------------------------------------------------------------------
# Community-invariant view  (Eqs. 7-10 of the paper)
# ---------------------------------------------------------------------------

class CommunityInvariantView(nn.Module):
    """Adaptive edge-retention distribution.

    For each edge (i, j) the per-edge Bernoulli logit is parameterised
    as a small MLP applied to a difference of spectral embeddings:

        h_ij = MLP(|u_i - u_j|^2)
        p_ij = rho_min + (1 - rho_min) * sigma(h_ij)

    so retention probabilities lie in [rho_min, 1].  At forward time we
    sample a Gumbel-sigmoid relaxation of edge masks; the masks are
    used to drop edges from the input graph before passing it to the
    GNN encoder.
    """

    def __init__(
        self,
        spectral_dim: int,
        hidden_dim: int = 32,
        rho_min: float = 0.2,
        tau: float = 1.0,
    ) -> None:
        super().__init__()
        self.rho_min = float(rho_min)
        self.tau = float(tau)
        self.mlp = nn.Sequential(
            nn.Linear(spectral_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def edge_logits(self, U: Tensor, edge_index: Tensor) -> Tensor:
        """Compute per-edge logits from spectral embeddings."""
        u_src = U[edge_index[0]]
        u_dst = U[edge_index[1]]
        diff_sq = (u_src - u_dst).pow(2)
        return self.mlp(diff_sq).squeeze(-1)

    def forward(
        self,
        U: Tensor,
        edge_index: Tensor,
        hard: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Return (sampled_edge_index, retention_probs).

        The returned `retention_probs` are the deterministic
        sigmoid-of-logit values (no Gumbel noise) used for the
        sparsity regularizer; the returned `sampled_edge_index`
        contains only edges with mask > 0.5 in the hard regime, or
        with soft masks > 0 in the soft regime.
        """
        logits = self.edge_logits(U, edge_index)
        soft_keep = self.rho_min + (1.0 - self.rho_min) * torch.sigmoid(logits)
        mask = gumbel_sigmoid(logits, tau=self.tau, hard=hard)
        # Re-scale the mask so retention floor is rho_min.
        eff_mask = self.rho_min + (1.0 - self.rho_min) * mask

        if hard:
            keep = eff_mask > 0.5
            new_edges = edge_index[:, keep]
            return new_edges, soft_keep
        # Soft regime: keep all edges but their messages are scaled.
        return edge_index, soft_keep, eff_mask  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Attribute-invariant view  (Eqs. 11-13 of the paper)
# ---------------------------------------------------------------------------

class AttributeInvariantView(nn.Module):
    """Adaptive feature-masking distribution.

    The per-node-per-feature retention probabilities are produced by
    a small MLP on the input features themselves:

        g_ik   = MLP(x_i)[k]
        p_ik   = rho_a_floor + (1 - rho_a_floor) * sigma(g_ik / tau)

    A Gumbel-sigmoid sample of the mask is element-wise multiplied
    into `x` to produce the augmented features.  The retention
    probabilities are returned for use in the sparsity regularizer
    in Eq. (13) of the paper.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        rho_floor: float = 0.1,
        tau: float = 1.0,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.rho_floor = float(rho_floor)
        self.tau = float(tau)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
        )
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def feature_logits(self, x: Tensor) -> Tensor:
        return self.mlp(x)

    def forward(
        self,
        x: Tensor,
        hard: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Return (masked_features, retention_probs)."""
        logits = self.feature_logits(x)
        soft_keep = self.rho_floor + (1.0 - self.rho_floor) * torch.sigmoid(logits)
        mask = gumbel_sigmoid(logits, tau=self.tau, hard=hard)
        eff_mask = self.rho_floor + (1.0 - self.rho_floor) * mask
        return x * eff_mask, soft_keep


# ---------------------------------------------------------------------------
# Sparsity regularizers (Eq. 13)
# ---------------------------------------------------------------------------

def edge_sparsity_regularizer(
    retention: Tensor, target: float,
) -> Tensor:
    """L2 penalty on the gap between the average retention and a target
    rate.  Used for the CI module: encourages the average retention
    rate over the graph to track `target`.
    """
    return (retention.mean() - target).pow(2)


def feature_sparsity_regularizer(
    retention: Tensor, target: float,
) -> Tensor:
    """Per-node L2 anchor.  `retention` is shape (N, F); the regularizer
    is  (1/N) * sum_i ( (1/F) sum_k p_ik  -  target )^2 ,
    matching Eq. (13) of the paper.
    """
    per_node = retention.mean(dim=1)
    return (per_node - target).pow(2).mean()
