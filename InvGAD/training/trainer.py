"""
Training loop for InvGAD.

The trainer performs:

1. Spectral preprocessing of the input graph (cached).
2. Optimization of the joint contrastive + sparsity objective with
   Adam.
3. Mini-batch contrastive training: at each step we sample a random
   subset of `batch_size` nodes and form positive / negative pairs
   inside that batch.
4. Label-free early stopping on the InfoNCE-variance proxy (Section
   6.1.4 of the paper); 5-fold node partition with the proxy
   averaged across folds for hyperparameter selection upstream.
5. Optional periodic AUROC logging on the held-out test labels for
   diagnostic purposes only — never used for selection.
"""

from __future__ import annotations

import os
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor
from torch_geometric.data import Data

from data.preprocess import precompute_spectral
from models.invgad import InvGAD
from utils.logger import TBLogger, setup_logger
from utils.metrics import auroc, auprc, recall_at_k


class Trainer:
    """End-to-end trainer for :class:`InvGAD`."""

    def __init__(
        self,
        model: InvGAD,
        data: Data,
        device: torch.device,
        spectral_K: int = 16,
        cache_dir: str = ".cache",
        cache_key: str = "graph",
        lr: float = 1e-3,
        weight_decay: float = 5e-5,
        batch_size: int = 1024,
        num_epochs: int = 300,
        warmup_epochs: int = 10,
        patience: int = 30,
        proxy_window: int = 5,
        log_dir: Optional[str] = None,
        log_every: int = 10,
        eval_every: int = 25,
        ckpt_dir: Optional[str] = None,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.batch_size = int(batch_size)
        self.num_epochs = int(num_epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.patience = int(patience)
        self.proxy_window = int(proxy_window)
        self.log_every = int(log_every)
        self.eval_every = int(eval_every)
        self.ckpt_dir = ckpt_dir
        if ckpt_dir:
            Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

        self.logger = setup_logger("invgad", log_dir=log_dir)
        self.tb = TBLogger(log_dir=log_dir)

        # Move data to device.
        self.data = data.to(device)

        # Precompute spectral features.
        self.logger.info(
            f"Precomputing bottom-{spectral_K} Laplacian eigenvectors..."
        )
        self.spectral = precompute_spectral(
            data.cpu() if data.is_cuda else data,
            K=spectral_K,
            cache_dir=cache_dir,
            cache_key=cache_key,
        ).to(device)

        # Optimizer.
        self.optim = torch.optim.Adam(
            self.model.parameters(),
            lr=lr, weight_decay=weight_decay,
        )

        # Bookkeeping.
        self._proxy_history: deque[float] = deque(maxlen=proxy_window)
        self._best_proxy: float = float("inf")
        self._best_state: Optional[dict] = None
        self._best_epoch: int = -1
        self._patience_counter: int = 0

    # =====================================================================
    # Training step
    # =====================================================================

    def _sample_batch(self) -> Tensor:
        """Uniform random mini-batch of node indices."""
        n = self.data.num_nodes
        if self.batch_size >= n:
            return torch.arange(n, device=self.device)
        idx = torch.randint(0, n, (self.batch_size,), device=self.device)
        return idx

    def _train_step(self, epoch: int) -> dict:
        self.model.train()
        self.optim.zero_grad()
        soft = epoch < self.warmup_epochs
        out = self.model(
            self.data.x, self.data.edge_index, self.spectral,
            sample_hard=not soft,
        )
        idx = self._sample_batch()
        loss, log = self.model.loss(out, node_idx=idx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        self.optim.step()
        log["proxy"] = self.model.info_nce_variance(out)
        return log

    # =====================================================================
    # Evaluation (diagnostic only — not used for model selection)
    # =====================================================================

    @torch.no_grad()
    def evaluate(self, alpha: Optional[float] = None) -> dict:
        self.model.eval()
        out = self.model(
            self.data.x, self.data.edge_index, self.spectral,
            sample_hard=False,
        )
        s, s_ci, s_ai = self.model.anomaly_scores(out, alpha=alpha)
        y = self.data.y.detach().cpu().numpy()
        s_np = s.detach().cpu().numpy()
        return {
            "auroc": auroc(y, s_np),
            "auprc": auprc(y, s_np),
            "recall@K": recall_at_k(y, s_np, k=None),
            "auroc_ci": auroc(y, s_ci.detach().cpu().numpy()),
            "auroc_ai": auroc(y, s_ai.detach().cpu().numpy()),
        }

    # =====================================================================
    # Main loop
    # =====================================================================

    def fit(self) -> dict:
        self.logger.info(
            f"Starting training: {self.num_epochs} epochs, "
            f"batch_size={self.batch_size}, "
            f"device={self.device}."
        )
        t_start = time.time()

        for epoch in range(1, self.num_epochs + 1):
            log = self._train_step(epoch)
            self._proxy_history.append(log["proxy"])
            smoothed = sum(self._proxy_history) / len(self._proxy_history)

            if epoch % self.log_every == 0:
                msg = (
                    f"epoch {epoch:4d} | "
                    f"loss {log['loss/total']:.4f} | "
                    f"info_nce {log['loss/info_nce']:.4f} | "
                    f"proxy {smoothed:.4f} | "
                    f"p_edge {log['stats/p_edge_mean']:.3f} | "
                    f"p_feat {log['stats/p_feat_mean']:.3f}"
                )
                self.logger.info(msg)
            self.tb.add_dict(log, step=epoch)
            self.tb.add_scalar("proxy/smoothed", smoothed, step=epoch)

            if epoch % self.eval_every == 0:
                ev = self.evaluate()
                self.logger.info(
                    f"  [diag] AUROC={ev['auroc']:.4f}  "
                    f"AUPRC={ev['auprc']:.4f}  "
                    f"Recall@K={ev['recall@K']:.4f}"
                )
                self.tb.add_dict(
                    {f"eval/{k}": v for k, v in ev.items()}, step=epoch,
                )

            # Early stopping on the label-free proxy.
            if epoch >= self.warmup_epochs + self.proxy_window:
                if smoothed < self._best_proxy - 1e-6:
                    self._best_proxy = smoothed
                    self._best_state = deepcopy(self.model.state_dict())
                    self._best_epoch = epoch
                    self._patience_counter = 0
                    if self.ckpt_dir:
                        torch.save(
                            self._best_state,
                            os.path.join(self.ckpt_dir, "best.pt"),
                        )
                else:
                    self._patience_counter += 1
                    if self._patience_counter >= self.patience:
                        self.logger.info(
                            f"Early stopping at epoch {epoch} "
                            f"(best epoch {self._best_epoch})."
                        )
                        break

        if self._best_state is not None:
            self.model.load_state_dict(self._best_state)
        elapsed = time.time() - t_start
        self.logger.info(
            f"Training done in {elapsed:.1f}s.  Best proxy={self._best_proxy:.4f} "
            f"@ epoch {self._best_epoch}."
        )
        final = self.evaluate()
        self.logger.info(
            f"Final test AUROC={final['auroc']:.4f}  "
            f"AUPRC={final['auprc']:.4f}  "
            f"Recall@K={final['recall@K']:.4f}"
        )
        self.tb.close()
        return final
