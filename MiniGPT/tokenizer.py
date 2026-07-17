"""Character-level tokenizer for MiniGPT.

This module is the first building block of the project because a GPT model
operates on token IDs, not raw text. For an educational from-scratch build,
a character tokenizer is the simplest place to start:

- Intuition: each distinct character in the training corpus becomes one token.
- Mathematics: we learn a bijection between a finite character set V and the
  integer index set {0, 1, ..., |V| - 1}. Text is converted into a sequence of
  integers, and integers are converted back into characters.
- Implementation: build two dictionaries, `stoi` (string to integer) and
  `itos` (integer to string), then provide `encode` and `decode` methods.
- Complexity: fitting is O(N) over the training text length; encoding and
  decoding are both O(L) over the sequence length.

Why this module exists:
- Transformer layers cannot consume raw strings.
- A stable vocabulary definition is required before embedding layers can be
  initialized.
- Saving and loading the tokenizer is necessary for reproducible training and
  inference.

Special tokens are included to support practical training workflows:
- <PAD>: padding for batched sequences if needed later
- <UNK>: fallback for unseen characters
- <BOS>: beginning-of-sequence marker
- <EOS>: end-of-sequence marker

The rest of the project will build on this exact vocabulary mapping.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


DEFAULT_SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]


@dataclass
class CharTokenizer:
    """A simple, production-friendly character tokenizer.

    Attributes:
        special_tokens: Tokens reserved for control flow and robustness.
        stoi: Mapping from token string to integer ID.
        itos: Mapping from integer ID to token string.
    """

    special_tokens: List[str] = field(default_factory=lambda: list(DEFAULT_SPECIAL_TOKENS))
    stoi: Dict[str, int] = field(default_factory=dict)
    itos: Dict[int, str] = field(default_factory=dict)

    def fit(self, text: str) -> "CharTokenizer":
        """Build the vocabulary from a training corpus.

        The vocabulary is the union of special tokens and all unique characters
        seen in the corpus. Characters are sorted to make the mapping stable and
        reproducible across runs.
        """

        unique_chars = sorted(set(text))
        tokens = list(self.special_tokens)
        for character in unique_chars:
            if character not in tokens:
                tokens.append(character)

        self.stoi = {token: index for index, token in enumerate(tokens)}
        self.itos = {index: token for token, index in self.stoi.items()}
        return self

    @classmethod
    def from_text(cls, text: str, special_tokens: Sequence[str] | None = None) -> "CharTokenizer":
        """Convenience constructor that fits directly on text."""

        tokenizer = cls(special_tokens=list(special_tokens) if special_tokens is not None else list(DEFAULT_SPECIAL_TOKENS))
        return tokenizer.fit(text)

    @property
    def vocab_size(self) -> int:
        """Return the total number of tokens in the vocabulary."""

        return len(self.stoi)

    @property
    def pad_id(self) -> int:
        return self.stoi["<PAD>"]

    @property
    def unk_id(self) -> int:
        return self.stoi["<UNK>"]

    @property
    def bos_id(self) -> int:
        return self.stoi["<BOS>"]

    @property
    def eos_id(self) -> int:
        return self.stoi["<EOS>"]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Convert text to token IDs.

        Args:
            text: Input string.
            add_bos: Whether to prepend the beginning-of-sequence token.
            add_eos: Whether to append the end-of-sequence token.
        """

        token_ids: List[int] = []
        if add_bos:
            token_ids.append(self.bos_id)

        for character in text:
            token_ids.append(self.stoi.get(character, self.unk_id))

        if add_eos:
            token_ids.append(self.eos_id)
        return token_ids

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        """Convert token IDs back to text.

        Args:
            token_ids: Sequence of integer IDs.
            skip_special_tokens: If True, control tokens are omitted from output.
        """

        special_token_set = set(self.special_tokens)
        characters: List[str] = []
        for token_id in token_ids:
            token = self.itos.get(int(token_id), "<UNK>")
            if skip_special_tokens and token in special_token_set:
                continue
            characters.append(token)
        return "".join(characters)

    def save(self, path: str | Path) -> None:
        """Persist the tokenizer configuration to disk as JSON."""

        payload = {
            "special_tokens": self.special_tokens,
            "stoi": self.stoi,
        }
        path = Path(path)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        """Load a tokenizer previously saved with `save`."""

        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        tokenizer = cls(special_tokens=list(payload["special_tokens"]))
        tokenizer.stoi = {str(key): int(value) for key, value in payload["stoi"].items()}
        tokenizer.itos = {index: token for token, index in tokenizer.stoi.items()}
        return tokenizer


def build_vocab(text: str, special_tokens: Sequence[str] | None = None) -> CharTokenizer:
    """Build and return a fitted character tokenizer.

    This helper keeps the public API very small and mirrors the vocabulary
    builder requirement in the project spec.
    """

    return CharTokenizer.from_text(text=text, special_tokens=special_tokens)


__all__ = ["CharTokenizer", "build_vocab", "DEFAULT_SPECIAL_TOKENS"]
