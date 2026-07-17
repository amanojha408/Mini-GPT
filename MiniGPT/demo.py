"""Command-line demo interface for MiniGPT.

This script is the simplest user-facing way to show how the project works.
It loads a trained checkpoint, reconstructs the tokenizer and model config,
accepts a prompt, and prints generated text.

Why this interface exists
-------------------------
A LinkedIn demo should be easy to run and easy to understand. A small CLI is
more reliable than a web UI for an educational from-scratch project because it
keeps the architecture visible:
- prompt in
- model sampling
- generated text out

Usage
-----
Train first:
    python train.py

Then run a demo prompt:
    python demo.py --prompt "To be, or not to be" --max_new_tokens 120

You can also try different decoding settings:
    python demo.py --prompt "The king" --temperature 0.8 --top_k 40
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from config import GPTConfig
from generate import generate_text
from model import MiniGPT
from tokenizer import CharTokenizer
from utils import load_checkpoint


DEFAULT_CHECKPOINT = Path("checkpoints/minigpt.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a MiniGPT text-generation demo")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--prompt", type=str, default="To be, or not to be")
    parser.add_argument("--max_new_tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--greedy", action="store_true")
    return parser.parse_args()


def build_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[MiniGPT, CharTokenizer]:
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    config_data = checkpoint["config"]
    tokenizer_data = checkpoint["tokenizer"]

    tokenizer = CharTokenizer(special_tokens=list(tokenizer_data["special_tokens"]))
    tokenizer.stoi = {str(key): int(value) for key, value in tokenizer_data["stoi"].items()}
    tokenizer.itos = {index: token for token, index in tokenizer.stoi.items()}

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=int(config_data["block_size"]),
        n_embd=int(config_data["n_embd"]),
        n_head=int(config_data["n_head"]),
        n_layer=int(config_data["n_layer"]),
        dropout=float(config_data["dropout"]),
        bias=bool(config_data.get("bias", True)),
        batch_size=int(config_data.get("batch_size", 64)),
        learning_rate=float(config_data.get("learning_rate", 3e-4)),
        weight_decay=float(config_data.get("weight_decay", 0.1)),
        max_iters=int(config_data.get("max_iters", 1)),
        eval_interval=int(config_data.get("eval_interval", 1)),
        eval_iters=int(config_data.get("eval_iters", 1)),
        device=str(device),
    )

    model = MiniGPT(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run train.py first to create checkpoints/minigpt.pt."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = build_model_from_checkpoint(checkpoint_path, device)

    print("MiniGPT Demo")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")
    print(f"Prompt: {args.prompt}")
    print("Generating...\n")

    output = generate_text(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        greedy=args.greedy,
        device=device,
    )

    print(output)


if __name__ == "__main__":
    main()
