"""Shared utilities for seeding, device selection, memory cleanup, and checkpointing."""

from __future__ import annotations

import gc
import json
import logging
import os
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score


def load_config(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(name: str = "banking77") -> logging.Logger:
    """Configure and return a clean stdout logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def set_seed(seed: int = 42) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch (CPU/MPS/CUDA)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select compute device preferring MPS (with fallback enabled), then CUDA, then CPU."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def cleanup_memory() -> None:
    """Aggressively reclaim Python and accelerator memory."""
    gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_json(data: Any, path: str | Path) -> None:
    """Write JSON data with UTF-8 encoding and clean formatting."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False)


def load_json(path: str | Path) -> Any:
    """Read JSON data from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def file_size_mb(path: str | Path) -> float:
    """Return file size in megabytes (MiB)."""
    return Path(path).stat().st_size / (1024 * 1024)


def dir_size_mb(path: str | Path) -> float:
    """Return total size of all files in a directory tree in megabytes (MiB)."""
    root = Path(path)
    if not root.exists():
        return 0.0
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def save_best_checkpoint(model: Any, tokenizer: Any, save_dir: Path) -> None:
    """Overwrite a single best checkpoint directory (save_total_limit=1 discipline)."""
    save_dir = Path(save_dir)
    tmp_dir = save_dir.parent / f".{save_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(tmp_dir)
    tokenizer.save_pretrained(tmp_dir)

    if save_dir.exists():
        shutil.rmtree(save_dir)
    tmp_dir.rename(save_dir)


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute accuracy and macro-F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def count_parameters(model: torch.nn.Module) -> int:
    """Count total parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters())
