"""Feed-forward network used inside each Transformer block.

Intuition
---------
After attention mixes information across positions, the feed-forward network
mixes information across features inside each token representation.

Mathematics
-----------
For each position independently, we apply the same two-layer MLP:

    h = GELU(xW_1 + b_1)
    y = hW_2 + b_2

This is position-wise, so it does not mix tokens across time. Attention handles
that part; the MLP handles feature transformation.

Implementation
--------------
The standard GPT block uses a hidden width of about 4x the embedding size.
We include dropout to regularize training.

Complexity
----------
This module is O(BTC_hidden) and is applied independently at every position.
It is cheaper than attention but still important for representational power.
"""

from __future__ import annotations

from torch import nn


class FeedForward(nn.Module):
    """Position-wise feed-forward network for Transformer blocks."""

    def __init__(self, n_embd: int, dropout: float = 0.1):
        super().__init__()
        hidden_dim = 4 * n_embd
        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


__all__ = ["FeedForward"]
