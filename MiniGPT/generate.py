"""Text generation helpers for MiniGPT.

This module provides a clean inference-facing API on top of the model's
internal `generate` method. The goal is to keep sampling logic explicit and
easy to experiment with.

Supported decoding strategies
-----------------------------
- greedy decoding: always choose the most likely next token
- temperature sampling: smooth or sharpen the probability distribution
- top-k sampling: restrict sampling to the k most probable tokens

Intuition
---------
Training teaches the model to predict the next token distribution. Generation
uses that distribution repeatedly to extend a prompt one token at a time.

Mathematics
-----------
Given logits z, temperature rescales them as z / T. Lower temperatures make the
softmax sharper; higher temperatures make it flatter. Top-k sampling keeps only
the largest k logits before softmax.

Implementation
--------------
The model already contains a `generate` method, but this file exposes a more
user-friendly wrapper for scripts and notebooks.

Complexity
----------
Each generated token requires one forward pass over the current context window,
so generation is O(new_tokens * model_cost).
"""

from __future__ import annotations

import torch

from model import MiniGPT
from tokenizer import CharTokenizer


def generate_text(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_k: int | None = None,
    greedy: bool = False,
    device: str | torch.device | None = None,
) -> str:
    """Generate text from a prompt using the trained model."""

    model.eval()
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)

    token_ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    if len(token_ids) == 0:
        token_ids = [tokenizer.bos_id]
    idx = torch.tensor([token_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -model.config.block_size :]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]

            if greedy:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / max(temperature, 1e-8)
                if top_k is not None:
                    values, _ = torch.topk(logits, top_k)
                    threshold = values[:, [-1]]
                    logits = torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_token), dim=1)

    return tokenizer.decode(idx[0].tolist(), skip_special_tokens=True)


__all__ = ["generate_text"]
