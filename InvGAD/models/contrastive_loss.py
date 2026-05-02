"""
Contrastive losses for InvGAD.

The training objective of InvGAD is the symmetrized InfoNCE between
two cross-views (community-invariant and attribute-invariant),
matching Eq.~(16) of the paper.  Negatives for each anchor are drawn
from the rest of the mini-batch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def info_nce_loss(
    z_s: Tensor,
    z_a: Tensor,
    tau: float = 0.5,
    symmetric: bool = True,
) -> Tensor:
    """Standard InfoNCE between two views.

    Parameters
    ----------
    z_s, z_a : Tensor of shape (B, D)
        Embeddings of the same B nodes under the two views.  Need not
        be l2-normalized; this function normalizes internally.
    tau : float
        Temperature.
    symmetric : bool
        If True, return the average of the two directions.
    """
    z_s = F.normalize(z_s, dim=1)
    z_a = F.normalize(z_a, dim=1)
    logits = z_s @ z_a.t() / tau                      # (B, B)
    targets = torch.arange(z_s.size(0), device=z_s.device)
    loss_sa = F.cross_entropy(logits, targets)
    if not symmetric:
        return loss_sa
    loss_as = F.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_sa + loss_as)


def per_node_info_nce(
    z_s: Tensor,
    z_a: Tensor,
    tau: float = 0.5,
) -> Tensor:
    """Return the *per-node* InfoNCE loss values (B,).

    Used by the InvGAD-variance proxy for label-free model selection
    (see :class:`training.trainer.Trainer`).
    """
    z_s = F.normalize(z_s, dim=1)
    z_a = F.normalize(z_a, dim=1)
    logits = z_s @ z_a.t() / tau
    targets = torch.arange(z_s.size(0), device=z_s.device)
    return F.cross_entropy(logits, targets, reduction="none")
