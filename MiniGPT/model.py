"""MiniGPT language model.

This file combines every architectural component into a complete GPT-like
causal language model.

Model pipeline
--------------
1. Token IDs -> token embeddings
2. Add positional embeddings
3. Pass through a stack of Transformer decoder blocks
4. Apply a final layer normalization
5. Project hidden states to vocabulary logits
6. Compute cross-entropy loss when targets are provided

Intuition
---------
Each layer refines the representation of the current context. By the end of the
stack, the model should assign a probability distribution over the next token
for every position in the sequence.

Mathematics
-----------
For a batch of token IDs x in [B, T], the model produces logits in [B, T, V].
If targets y are provided, we flatten both tensors to compute cross-entropy over
all positions:

    loss = CE(logits.reshape(BT, V), targets.reshape(BT))

Implementation
--------------
The model is intentionally compact and readable. It exposes `forward` for
training and `generate` for autoregressive sampling.

Complexity
----------
- Embedding and projection: O(BTC)
- Each Transformer block: dominated by attention, O(BT^2C)
- Generation with autoregressive decoding runs one forward pass per new token.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from config import GPTConfig
from embedding import TokenEmbedding
from positional_encoding import LearnedPositionalEncoding
from transformer_block import TransformerBlock


class MiniGPT(nn.Module):
    """A compact GPT-style causal language model built from scratch."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.token_embedding = TokenEmbedding(config.vocab_size, config.n_embd)
        self.position_embedding = LearnedPositionalEncoding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    n_embd=config.n_embd,
                    n_head=config.n_head,
                    block_size=config.block_size,
                    dropout=config.dropout,
                    bias=config.bias,
                )
                for _ in range(config.n_layer)
            ]
        )
        self.final_layer_norm = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying is standard in GPT-style models and reduces parameter count.
        self.lm_head.weight = self.token_embedding.embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize linear and embedding weights with a small normal distribution."""

        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        """Run a forward pass.

        Args:
            idx: Token IDs with shape [B, T].
            targets: Optional next-token targets with shape [B, T].

        Returns:
            logits: [B, T, vocab_size]
            loss: scalar tensor if targets are provided, else None
        """

        batch_size, sequence_length = idx.shape
        if sequence_length > self.config.block_size:
            raise ValueError("sequence length exceeds block size")

        x = self.token_embedding(idx)
        x = self.position_embedding(x)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        x = self.final_layer_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            logits_flat = logits.view(batch_size * sequence_length, -1)
            targets_flat = targets.view(batch_size * sequence_length)
            loss = nn.functional.cross_entropy(logits_flat, targets_flat)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample new tokens from the model."""

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)

            if top_k is not None:
                values, _ = torch.topk(logits, top_k)
                threshold = values[:, [-1]]
                logits = torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


__all__ = ["MiniGPT"]
