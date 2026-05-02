"""
Configuration helpers for InvGAD.

Configs are stored as YAML files in `configs/`; this module provides
loading, merging (CLI overrides on top of file values), and a
`set_seed` helper for full reproducibility.
"""

from __future__ import annotations

import os
import random
from copy import deepcopy
from typing import Any, Mapping

import numpy as np
import torch
import yaml


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_dicts(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict:
    """Recursive dictionary merge; `overrides` wins."""
    out: dict = deepcopy(dict(base))
    for k, v in overrides.items():
        if (
            k in out
            and isinstance(out[k], dict)
            and isinstance(v, dict)
        ):
            out[k] = merge_dicts(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_config(
    config_path: str,
    default_path: str = "configs/default.yaml",
) -> dict:
    """Load a config, merged on top of the default."""
    cfg = {}
    if default_path and os.path.isfile(default_path):
        cfg = load_yaml(default_path)
    if config_path and config_path != default_path:
        cfg = merge_dicts(cfg, load_yaml(config_path))
    return cfg


def set_seed(seed: int) -> None:
    """Set every random-number generator we use."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    return torch.device(device)
