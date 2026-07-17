"""Utility helpers for MiniGPT.

This module collects non-model logic that is used across training and
inference. Keeping these helpers separate prevents the core model code from
becoming cluttered with boilerplate.

Typical responsibilities here:
- reproducibility
- parameter counting
- checkpoint save/load
- device selection helpers
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in a PyTorch model."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def get_device(preferred: str | None = None) -> torch.device:
    """Resolve a torch.device from a preferred string or available hardware."""

    if preferred is not None:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(path: str | Path, payload: Dict[str, Any]) -> None:
    """Save a checkpoint payload with torch.save.

    The payload should usually contain:
    - model_state_dict
    - optimizer_state_dict
    - config
    - tokenizer metadata
    - training step
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    """Load a checkpoint saved with `save_checkpoint`."""

    return torch.load(Path(path), map_location=map_location)


def save_json(path: str | Path, payload: Dict[str, Any]) -> None:
    """Convenience helper for writing JSON metadata."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


__all__ = ["set_seed", "count_parameters", "get_device", "save_checkpoint", "load_checkpoint", "save_json"]
