#!/usr/bin/env python
"""
Evaluate a trained InvGAD checkpoint on a dataset.

Usage
-----
    python -m scripts.test --config configs/cora.yaml --ckpt runs/cora/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from data.loaders import load_dataset
from models.invgad import InvGAD
from training.evaluation import evaluate_model
from utils.config import get_device, load_config, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate InvGAD")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--dataset", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--alpha", type=float, default=None,
                   help="Override the s_CI / s_AI mixing coefficient.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.dataset: cfg["dataset"]["name"] = args.dataset
    if args.device:  cfg["training"]["device"] = args.device

    set_seed(cfg["training"]["seed"])
    device = get_device(cfg["training"].get("device", "auto"))

    data = load_dataset(
        name=cfg["dataset"]["name"],
        root=cfg["dataset"].get("root", "./datasets"),
        inject=cfg["dataset"].get("inject_anomalies", True),
        p_struct=cfg["dataset"].get("p_struct", 0.05),
        p_attr=cfg["dataset"].get("p_attr", 0.05),
        seed=cfg["training"]["seed"],
    )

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
        tau_gumbel=float(cfg["model"]["tau_gumbel"]),
        tau_contrastive=float(cfg["model"]["tau_contrastive"]),
        lambda_s=float(cfg["model"]["lambda_s"]),
        lambda_a=float(cfg["model"]["lambda_a"]),
        beta_s=float(cfg["model"]["beta_s"]),
        alpha=float(cfg["model"]["alpha"]),
    )
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state)

    metrics = evaluate_model(
        model=model,
        data=data,
        device=device,
        spectral_K=K,
        cache_dir=cfg["training"].get("cache_dir", ".cache"),
        cache_key=cfg["dataset"]["name"].lower(),
        alpha=args.alpha,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
