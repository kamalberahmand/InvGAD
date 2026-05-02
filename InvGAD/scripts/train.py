#!/usr/bin/env python
"""
Train an InvGAD model.

Usage
-----
    python -m scripts.train --config configs/cora.yaml
    python -m scripts.train --config configs/default.yaml --dataset Cora --seed 0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running both as `python scripts/train.py` and `python -m scripts.train`.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from data.loaders import load_dataset
from models.invgad import InvGAD
from training.trainer import Trainer
from utils.config import get_device, load_config, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train InvGAD")
    p.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to YAML config.",
    )
    p.add_argument("--dataset", type=str, default=None,
                   help="Override config dataset.name.")
    p.add_argument("--seed", type=int, default=None,
                   help="Override config seed.")
    p.add_argument("--device", type=str, default=None,
                   help="cuda | cpu | auto.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--log_dir", type=str, default=None)
    p.add_argument("--ckpt_dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # CLI overrides.
    if args.dataset:    cfg["dataset"]["name"] = args.dataset
    if args.seed is not None:    cfg["training"]["seed"] = args.seed
    if args.device:     cfg["training"]["device"] = args.device
    if args.epochs:     cfg["training"]["num_epochs"] = args.epochs
    if args.log_dir:    cfg["training"]["log_dir"] = args.log_dir
    if args.ckpt_dir:   cfg["training"]["ckpt_dir"] = args.ckpt_dir

    set_seed(cfg["training"]["seed"])
    device = get_device(cfg["training"].get("device", "auto"))

    # ---------------- Data ----------------
    ds_cfg = cfg["dataset"]
    data = load_dataset(
        name=ds_cfg["name"],
        root=ds_cfg.get("root", "./datasets"),
        inject=ds_cfg.get("inject_anomalies", True),
        p_struct=ds_cfg.get("p_struct", 0.05),
        p_attr=ds_cfg.get("p_attr", 0.05),
        seed=cfg["training"]["seed"],
    )

    # ---------------- Model ---------------
    K = int(cfg["model"].get("spectral_K", 16))
    model = InvGAD(
        in_dim=data.x.size(1),
        spectral_dim=K,
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        out_dim=int(cfg["model"]["out_dim"]),
        encoder=cfg["model"]["encoder"],
        encoder_layers=int(cfg["model"]["encoder_layers"]),
        encoder_dropout=float(cfg["model"]["encoder_dropout"]),
        rho_min=float(cfg["model"]["rho_min"]),
        rho_a=float(cfg["model"]["rho_a"]),
        ci_hidden=int(cfg["model"].get("ci_hidden", 32)),
        ai_hidden=int(cfg["model"].get("ai_hidden", 64)),
        tau_gumbel=float(cfg["model"]["tau_gumbel"]),
        tau_contrastive=float(cfg["model"]["tau_contrastive"]),
        lambda_s=float(cfg["model"]["lambda_s"]),
        lambda_a=float(cfg["model"]["lambda_a"]),
        beta_s=float(cfg["model"]["beta_s"]),
        alpha=float(cfg["model"]["alpha"]),
    )

    # ---------------- Trainer -------------
    tr_cfg = cfg["training"]
    trainer = Trainer(
        model=model,
        data=data,
        device=device,
        spectral_K=K,
        cache_dir=tr_cfg.get("cache_dir", ".cache"),
        cache_key=ds_cfg["name"].lower(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
        batch_size=int(tr_cfg["batch_size"]),
        num_epochs=int(tr_cfg["num_epochs"]),
        warmup_epochs=int(tr_cfg.get("warmup_epochs", 10)),
        patience=int(tr_cfg.get("patience", 30)),
        proxy_window=int(tr_cfg.get("proxy_window", 5)),
        log_dir=tr_cfg.get("log_dir"),
        log_every=int(tr_cfg.get("log_every", 10)),
        eval_every=int(tr_cfg.get("eval_every", 25)),
        ckpt_dir=tr_cfg.get("ckpt_dir"),
    )

    metrics = trainer.fit()
    print("\n=== Final test metrics ===")
    for k, v in metrics.items():
        print(f"{k:>12s} : {v:.4f}")


if __name__ == "__main__":
    main()
