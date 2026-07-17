"""Configuration objects for MiniGPT.

The goal of this file is to centralize all architectural and training hyper-
parameters in one place so the rest of the code stays readable and reusable.

Why this exists
---------------
GPT-style code becomes much easier to understand when model sizes, optimizer
settings, and training knobs are not scattered across multiple files.

Intuition
---------
A configuration object is the contract for the entire project. Every module can
import it and agree on the same dimensions:
- vocabulary size
- block size
- embedding width
- number of heads
- number of layers

Mathematics
-----------
These values determine tensor shapes throughout the network:
- input tokens: [B, T]
- embeddings: [B, T, C]
- attention heads: [B, H, T, C/H]
- logits: [B, T, V]

Implementation
--------------
We use a dataclass because it is explicit, lightweight, and easy to print or
serialize if needed.

Complexity
----------
The configuration object has no meaningful runtime cost; it is just a container
for constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import torch


@dataclass
class GPTConfig:
    """Hyperparameters for the MiniGPT model and training loop."""

    vocab_size: int
    block_size: int = 128
    n_embd: int = 256
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1
    bias: bool = True
    batch_size: int = 64
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    max_iters: int = 5000
    eval_interval: int = 500
    eval_iters: int = 100
    seed: int = 42
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    def head_dim(self) -> int:
        """Return the dimension assigned to each attention head."""

        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        return self.n_embd // self.n_head


DEFAULT_TINY_GPT_CONFIG = {
    "block_size": 128,
    "n_embd": 256,
    "n_head": 4,
    "n_layer": 4,
    "dropout": 0.1,
}


__all__ = ["GPTConfig", "DEFAULT_TINY_GPT_CONFIG"]
