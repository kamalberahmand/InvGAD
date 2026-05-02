"""
Lightweight logging utilities.

Provides a tiered logger that always writes to stdout / file and
optionally mirrors metrics to TensorBoard if it is installed.  No
hard dependency on TensorBoard.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = "invgad",
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Return a configured logger that writes to stdout and (if
    `log_dir` is given) to `<log_dir>/train.log`.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname).1s | %(message)s",
        datefmt="%H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, "train.log"))
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class TBLogger:
    """Optional TensorBoard mirror.  Becomes a no-op if the package
    is unavailable."""

    def __init__(self, log_dir: Optional[str]) -> None:
        self._writer = None
        if log_dir is None:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self._writer = SummaryWriter(log_dir=log_dir)
        except Exception:
            self._writer = None

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        if self._writer is None:
            return
        try:
            self._writer.add_scalar(tag, value, step)
        except Exception:
            pass

    def add_dict(self, d: dict, step: int) -> None:
        for k, v in d.items():
            try:
                self.add_scalar(k, float(v), step)
            except Exception:
                pass

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.flush()
                self._writer.close()
            except Exception:
                pass


class Timer:
    """Context-manager timer used for sectional profiling."""

    def __init__(self) -> None:
        self.t0 = 0.0
        self.dt = 0.0

    def __enter__(self) -> "Timer":
        self.t0 = time.time()
        return self

    def __exit__(self, *args) -> None:
        self.dt = time.time() - self.t0
