"""Causal multi-head self-attention for MiniGPT.

This is the core mechanism that makes GPT autoregressive.

Intuition
---------
For each position in the sequence, the model should only look at earlier tokens
and the current token, never future tokens. Causal attention enforces this by
masking out illegal connections.

Mathematics
-----------
Given input X in R^{B x T x C}, we compute queries, keys, and values:

    Q = XW_Q,  K = XW_K,  V = XW_V

For a single head, attention scores are:

    A = QK^T / sqrt(d_k)

We apply a lower-triangular causal mask so positions j > i are ignored:

    A_ij = -inf for j > i

Then we normalize with softmax and form the weighted sum:

    softmax(A) V

For multi-head attention, the same process is run in parallel across heads,
then concatenated and projected back to the model dimension.

Implementation
--------------
This module exposes both a helper for scaled dot-product attention and a full
`MultiHeadSelfAttention` layer.

Complexity
----------
Attention is O(B * H * T^2 * d_head) because every token compares against every
previous token. This quadratic cost is the main bottleneck of standard GPT.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    causal_mask: torch.Tensor,
    dropout: nn.Dropout | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked attention for one or more heads.

    Expected shapes:
    - query: [B, H, T, D]
    - key:   [B, H, T, D]
    - value: [B, H, T, D]
    - mask:  [T, T] or [1, 1, T, T]

    Returns:
    - output: [B, H, T, D]
    - weights: [B, H, T, T]
    """

    head_dim = query.size(-1)
    scores = (query @ key.transpose(-2, -1)) / math.sqrt(head_dim)
    scores = scores.masked_fill(causal_mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    output = weights @ value
    return output, weights


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention used inside each Transformer block."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1, bias: bool = True):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size

        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        causal_mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply masked self-attention to x with shape [B, T, C]."""

        batch_size, sequence_length, channel_dim = x.shape
        if sequence_length > self.block_size:
            raise ValueError("sequence length exceeds block size")

        qkv = self.qkv(x)
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.view(batch_size, sequence_length, self.n_head, self.head_dim).transpose(1, 2)
        key = key.view(batch_size, sequence_length, self.n_head, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, sequence_length, self.n_head, self.head_dim).transpose(1, 2)

        mask = self.causal_mask[:, :, :sequence_length, :sequence_length]
        attn_output, _ = scaled_dot_product_attention(query, key, value, mask, self.attn_dropout)

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, sequence_length, channel_dim)
        attn_output = self.out_proj(attn_output)
        return self.resid_dropout(attn_output)


__all__ = ["scaled_dot_product_attention", "MultiHeadSelfAttention"]
