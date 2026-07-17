"""Token embedding layer for MiniGPT.

Embeddings are the first learned transformation in a GPT model.

Intuition
---------
Token IDs are integers and do not carry geometry. An embedding layer converts
those discrete IDs into dense vectors so the model can learn similarity,
context, and compositional structure.

Mathematics
-----------
If the vocabulary size is V and embedding width is C, the embedding table is a
learned matrix E in R^{V x C}. For an input token id t, the output vector is:

    x_t = E[t]

For a batch of tokens with shape [B, T], the embedding output has shape
[B, T, C].

Implementation
--------------
This module uses `torch.nn.Embedding`. We keep it small and explicit because the
important part is understanding that each token ID is a row lookup.

Complexity
----------
Lookup is O(1) per token, so a full batch is O(BT).
"""

from __future__ import annotations

import torch
from torch import nn


class TokenEmbedding(nn.Module):
    """Learn an embedding vector for each token in the vocabulary."""

    def __init__(self, vocab_size: int, n_embd: int):
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if n_embd <= 0:
            raise ValueError("n_embd must be positive")
        self.embedding = nn.Embedding(vocab_size, n_embd)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map token IDs of shape [B, T] to embeddings of shape [B, T, C]."""

        return self.embedding(token_ids)


__all__ = ["TokenEmbedding"]
