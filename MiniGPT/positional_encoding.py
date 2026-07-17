"""Learned positional embeddings for MiniGPT.

Why positional information is required
--------------------------------------
Self-attention is permutation-invariant: without extra information, the model
cannot tell whether a token appeared early or late in the sequence.

Intuition
---------
We add a learned vector for each position in the context window. The token
embedding tells the model *what* the token is, and the positional embedding
tells it *where* the token is.

Mathematics
-----------
For token embedding x in R^{B x T x C} and positional embedding p in
R^{T x C}, the combined representation is:

    h = x + p

Broadcasting expands p across the batch dimension, producing shape [B, T, C].

Implementation
--------------
This is the standard GPT approach: a learnable table indexed by position.

Complexity
----------
Adding position embeddings is O(BT) and memory usage is O(TC) for the table.
"""

from __future__ import annotations

import torch
from torch import nn


class LearnedPositionalEncoding(nn.Module):
    """Learn a positional vector for each location in the context window."""

    def __init__(self, block_size: int, n_embd: int):
        super().__init__()
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if n_embd <= 0:
            raise ValueError("n_embd must be positive")
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.block_size = block_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional embeddings to an input tensor of shape [B, T, C]."""

        batch_size, sequence_length, _ = x.shape
        if sequence_length > self.block_size:
            raise ValueError("sequence length exceeds block size")

        positions = torch.arange(sequence_length, device=x.device)
        pos_emb = self.position_embedding(positions)
        return x + pos_emb.unsqueeze(0)


__all__ = ["LearnedPositionalEncoding"]
