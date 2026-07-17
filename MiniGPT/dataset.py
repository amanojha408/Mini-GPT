"""Dataset utilities for MiniGPT.

This module prepares tokenized text for language-model training.

Why this module exists
----------------------
A GPT-style model predicts the next token in a sequence. That means the input
must be organized into many overlapping windows of fixed length:

    x = [t_0, t_1, ..., t_{T-1}]
    y = [t_1, t_2, ..., t_T]

The model sees x and learns to predict y token by token.

Intuition
---------
If we feed the model one very long sequence at once, training becomes awkward
and memory-heavy. Instead, we cut the corpus into chunks of length
`block_size + 1`. Each chunk yields one training example.

Mathematics
-----------
Given a token stream of length N and block size T:

- Input sample i is x_i = tokens[i : i + T]
- Target sample i is y_i = tokens[i + 1 : i + T + 1]

The two sequences are shifted by one position, which is exactly the next-token
prediction objective used by GPT.

Implementation
--------------
This file provides:
- `LanguageModelDataset`: a torch Dataset producing (x, y) pairs
- `load_text_file`: a small helper for reading plain-text corpora
- `train_val_split`: a deterministic split for reproducible experiments
- `build_dataloader`: convenience function for batching

Tensor shapes
-------------
If `block_size = T` and `batch_size = B`:
- x has shape [B, T]
- y has shape [B, T]

Complexity
----------
- Dataset indexing is O(T) per sample because each sample copies a slice.
- DataLoader batching is handled by PyTorch.
- The split is O(N) to slice the token list once.

The module is intentionally simple and explicit so the training loop remains
transparent when we implement it later.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from tokenizer import CharTokenizer


@dataclass(frozen=True)
class DatasetSplit:
    """Container for a train/validation token split."""

    train_tokens: List[int]
    val_tokens: List[int]


def load_text_file(path: str | Path, encoding: str = "utf-8") -> str:
    """Read a plain-text file from disk.

    This helper keeps file I/O separate from dataset logic so later modules can
    reuse it for Tiny Shakespeare or any other corpus.
    """

    return Path(path).read_text(encoding=encoding)


def train_val_split(tokens: Sequence[int], split_ratio: float = 0.9) -> DatasetSplit:
    """Split a token sequence into train and validation portions.

    Args:
        tokens: Full tokenized corpus.
        split_ratio: Fraction of tokens to allocate to training.

    Returns:
        DatasetSplit with contiguous train and validation slices.
    """

    if not 0.0 < split_ratio < 1.0:
        raise ValueError("split_ratio must be between 0 and 1")
    split_index = int(len(tokens) * split_ratio)
    train_tokens = list(tokens[:split_index])
    val_tokens = list(tokens[split_index:])
    return DatasetSplit(train_tokens=train_tokens, val_tokens=val_tokens)


class LanguageModelDataset(Dataset):
    """Create overlapping input-target pairs for next-token prediction.

    Each item in the dataset is a tuple `(x, y)` where:
    - x is a length-`block_size` tensor of token IDs
    - y is the same sequence shifted one step to the right
    """

    def __init__(self, tokens: Sequence[int], block_size: int):
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if len(tokens) < block_size + 1:
            raise ValueError("tokens must contain at least block_size + 1 elements")

        self.tokens = list(tokens)
        self.block_size = block_size

    def __len__(self) -> int:
        # The last valid window starts at len(tokens) - block_size - 1.
        return len(self.tokens) - self.block_size

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError("index out of range")

        x = torch.tensor(self.tokens[index : index + self.block_size], dtype=torch.long)
        y = torch.tensor(self.tokens[index + 1 : index + self.block_size + 1], dtype=torch.long)
        return x, y


def build_dataset_from_text(
    text: str,
    block_size: int,
    split_ratio: float = 0.9,
    special_tokens: Sequence[str] | None = None,
) -> tuple[CharTokenizer, LanguageModelDataset, LanguageModelDataset]:
    """Convenience helper that fits a tokenizer and builds train/val datasets.

    This is useful for the Tiny Shakespeare workflow where we start from raw
    text and want an end-to-end preprocessing pipeline.
    """

    tokenizer = CharTokenizer.from_text(text, special_tokens=special_tokens)
    token_ids = tokenizer.encode(text)
    split = train_val_split(token_ids, split_ratio=split_ratio)
    train_dataset = LanguageModelDataset(split.train_tokens, block_size=block_size)
    val_dataset = LanguageModelDataset(split.val_tokens, block_size=block_size)
    return tokenizer, train_dataset, val_dataset


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a PyTorch DataLoader for language-model batches.

    For autoregressive training we usually want fixed-size batches, so dropping
    the last partial batch is a sensible default.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


__all__ = [
    "DatasetSplit",
    "LanguageModelDataset",
    "load_text_file",
    "train_val_split",
    "build_dataset_from_text",
    "build_dataloader",
]
