"""Transformer decoder block for MiniGPT.

A GPT model stacks several identical decoder blocks. Each block contains:
1. Layer normalization
2. Causal multi-head self-attention
3. Residual connection
4. Layer normalization
5. Feed-forward network
6. Residual connection

Intuition
---------
Attention decides which previous tokens matter. The feed-forward network then
processes each token's features independently. Residual paths help optimization
by making it easier for gradients to flow through deep stacks.

Mathematics
-----------
If x is the incoming hidden state, a decoder block computes:

    x = x + Attention(LN(x))
    x = x + FFN(LN(x))

This is the standard pre-norm Transformer arrangement used in modern GPT-style
models.

Implementation
--------------
We keep the block explicit so the training dynamics are easy to trace in a
teaching setting.

Complexity
----------
The block cost is dominated by attention: O(B * T^2 * C).
"""

from __future__ import annotations

import torch
from torch import nn

from attention import MultiHeadSelfAttention
from feed_forward import FeedForward


class TransformerBlock(nn.Module):
    """A single GPT decoder block with pre-norm residual structure."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1, bias: bool = True):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadSelfAttention(n_embd=n_embd, n_head=n_head, block_size=block_size, dropout=dropout, bias=bias)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd=n_embd, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.ffn(self.ln_2(x))
        return x


__all__ = ["TransformerBlock"]
