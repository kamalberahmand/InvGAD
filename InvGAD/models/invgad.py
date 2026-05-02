"""
InvGAD: Adaptive Invariance Modeling for Graph Anomaly Detection.

This module wires together the four building blocks of the framework:

  1. :class:`models.invariance_module.CommunityInvariantView` — adaptive
     edge-sampling (CI) view generator.
  2. :class:`models.invariance_module.AttributeInvariantView` — adaptive
     feature-mask (AI) view generator.
  3. :class:`models.encoder._BaseEncoder` — shared GNN encoder
     (default: 2-layer GCN with output dim 128).
  4. :func:`models.contrastive_loss.info_nce_loss` — symmetric InfoNCE
     between the two views.

The anomaly score for each node is the convex combination of the two
view-vs-original cross-view discrepancies (Eqs. 18-20 of the paper):

    s(v) = alpha * s_CI(v) + (1 - alpha) * s_AI(v)

with `s_CI(v) = 1 - cos(z^(s), z)` and `s_AI(v) = 1 - cos(z^(a), z)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .contrastive_loss import info_nce_loss, per_node_info_nce
from .encoder import build_encoder
from .invariance_module import (
    AttributeInvariantView,
    CommunityInvariantView,
    edge_sparsity_regularizer,
    feature_sparsity_regularizer,
)


@dataclass
class InvGADOutput:
    """Bundle of forward-pass outputs."""
    z: Tensor              # (N, D)  unperturbed embedding
    z_s: Tensor            # (N, D)  CI-view embedding
    z_a: Tensor            # (N, D)  AI-view embedding
    p_edge: Tensor         # (E,)    edge retention probabilities
    p_feat: Tensor         # (N, F)  feature retention probabilities
    edge_index_ci: Tensor  # CI-sampled edges (hard regime)
    x_ai: Tensor           # AI-augmented features


class InvGAD(nn.Module):
    """End-to-end InvGAD model."""

    def __init__(
        self,
        in_dim: int,
        spectral_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 128,
        encoder: str = "gcn",
        encoder_layers: int = 2,
        encoder_dropout: float = 0.5,
        rho_min: float = 0.2,
        rho_a: float = 0.7,
        ci_hidden: int = 32,
        ai_hidden: int = 64,
        tau_gumbel: float = 1.0,
        tau_contrastive: float = 0.5,
        lambda_s: float = 1e-2,
        lambda_a: float = 1e-2,
        beta_s: float = 1e-1,
        alpha: float = 0.5,
    ) -> None:
        super().__init__()

        # --- Modules ----------------------------------------------------------
        self.ci_view = CommunityInvariantView(
            spectral_dim=spectral_dim,
            hidden_dim=ci_hidden,
            rho_min=rho_min,
            tau=tau_gumbel,
        )
        self.ai_view = AttributeInvariantView(
            feature_dim=in_dim,
            hidden_dim=ai_hidden,
            rho_floor=0.1,
            tau=tau_gumbel,
        )
        self.encoder = build_encoder(
            name=encoder,
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_layers=encoder_layers,
            dropout=encoder_dropout,
        )

        # --- Hyperparameters --------------------------------------------------
        self.rho_a = float(rho_a)
        self.rho_min = float(rho_min)
        self.tau_contrastive = float(tau_contrastive)
        self.lambda_s = float(lambda_s)
        self.lambda_a = float(lambda_a)
        self.beta_s = float(beta_s)
        self.alpha = float(alpha)
        self.out_dim = int(out_dim)

    # =====================================================================
    # Forward
    # =====================================================================

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        spectral: Tensor,
        sample_hard: bool = True,
    ) -> InvGADOutput:
        """Run all three encodings (CI view, AI view, unperturbed)."""

        # Unperturbed embedding (the "anchor" referenced in Eq. 18-19).
        z = self.encoder(x, edge_index)

        # CI view: adaptive edge sampling.
        if sample_hard:
            edge_index_s, p_edge = self.ci_view(spectral, edge_index, hard=True)
            z_s = self.encoder(x, edge_index_s)
        else:
            edge_index_s, p_edge, eff_mask = self.ci_view(
                spectral, edge_index, hard=False,
            )
            # Soft regime: scale messages by mask (used during warm-up only).
            z_s = self.encoder(x, edge_index_s)

        # AI view: adaptive feature masking.
        x_a, p_feat = self.ai_view(x, hard=sample_hard)
        z_a = self.encoder(x_a, edge_index)

        return InvGADOutput(
            z=z, z_s=z_s, z_a=z_a,
            p_edge=p_edge, p_feat=p_feat,
            edge_index_ci=edge_index_s, x_ai=x_a,
        )

    # =====================================================================
    # Loss
    # =====================================================================

    def loss(
        self,
        out: InvGADOutput,
        node_idx: Optional[Tensor] = None,
    ) -> Tuple[Tensor, dict]:
        """Total training loss: InfoNCE + two sparsity regularizers
        + spectral fidelity term, matching Eq.~(17) of the paper.
        """
        if node_idx is None:
            node_idx = torch.arange(out.z.size(0), device=out.z.device)

        z_s = out.z_s[node_idx]
        z_a = out.z_a[node_idx]

        l_inv = info_nce_loss(z_s, z_a, tau=self.tau_contrastive)
        l_omega_s = edge_sparsity_regularizer(out.p_edge, target=self.rho_min)
        l_omega_a = feature_sparsity_regularizer(out.p_feat, target=self.rho_a)

        # Spectral fidelity: mild beta_s anchor toward 1 (keep most edges
        # informative); the strict spectral preservation is enforced
        # implicitly via the CI module's parameterisation.
        l_spectral = (out.p_edge - 1.0).pow(2).mean()

        total = (
            l_inv
            + self.lambda_s * l_omega_s
            + self.lambda_a * l_omega_a
            + self.beta_s * l_spectral
        )
        log = {
            "loss/total": float(total.detach()),
            "loss/info_nce": float(l_inv.detach()),
            "loss/omega_s": float(l_omega_s.detach()),
            "loss/omega_a": float(l_omega_a.detach()),
            "loss/spectral": float(l_spectral.detach()),
            "stats/p_edge_mean": float(out.p_edge.mean().detach()),
            "stats/p_feat_mean": float(out.p_feat.mean().detach()),
        }
        return total, log

    # =====================================================================
    # Anomaly scoring  (Eqs. 18-20)
    # =====================================================================

    @torch.no_grad()
    def anomaly_scores(
        self, out: InvGADOutput, alpha: Optional[float] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Return (s, s_CI, s_AI) per node."""
        a = self.alpha if alpha is None else float(alpha)
        z = F.normalize(out.z, dim=1)
        z_s = F.normalize(out.z_s, dim=1)
        z_a = F.normalize(out.z_a, dim=1)
        s_ci = 1.0 - (z_s * z).sum(dim=1)
        s_ai = 1.0 - (z_a * z).sum(dim=1)
        s = a * s_ci + (1.0 - a) * s_ai
        return s, s_ci, s_ai

    # =====================================================================
    # Label-free validation proxy: variance of per-node InfoNCE
    # =====================================================================

    @torch.no_grad()
    def info_nce_variance(self, out: InvGADOutput) -> float:
        """Per-batch variance of the per-node InfoNCE loss.  Used as a
        label-free model-selection criterion (Section 6.1.4 of the
        paper).  Lower is better.
        """
        per_node = per_node_info_nce(
            out.z_s, out.z_a, tau=self.tau_contrastive,
        )
        return float(per_node.var(unbiased=False).detach())
