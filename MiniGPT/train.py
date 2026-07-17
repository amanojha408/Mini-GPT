"""Training script for MiniGPT.

This file ties together the dataset, model, optimizer, checkpointing, and
validation loop. It is intentionally written as a readable educational script
rather than a framework-heavy training system.

Workflow
--------
1. Load or download Tiny Shakespeare
2. Fit the character tokenizer
3. Split into train and validation sets
4. Build DataLoaders
5. Train the MiniGPT model
6. Evaluate periodically
7. Save checkpoints

Intuition
---------
Language-model training is just repeated next-token prediction on many short
windows of text. The model learns to assign high probability to the correct
next character in context.

Mathematics
-----------
We minimize cross-entropy between the predicted logits and the true shifted
target tokens. AdamW updates the parameters using gradient information and
weight decay regularization.

Complexity
----------
Training cost is dominated by attention inside each block. For a sequence of
length T, the per-batch cost grows roughly with T^2.
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

import torch
from torch.optim import AdamW
from tqdm import tqdm

from config import GPTConfig, DEFAULT_TINY_GPT_CONFIG
from dataset import build_dataset_from_text, build_dataloader, load_text_file
from generate import generate_text
from model import MiniGPT
from tokenizer import CharTokenizer
from utils import count_parameters, load_checkpoint, save_checkpoint, set_seed

TINY_SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download_tiny_shakespeare(destination: Path) -> None:
    """Download the Tiny Shakespeare dataset if it is not already present."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, destination)


def estimate_loss(model: MiniGPT, dataloader, device: torch.device, eval_iters: int) -> float:
    """Estimate average validation loss over a fixed number of batches."""

    model.eval()
    losses = []
    with torch.no_grad():
        for i, (x, y) in enumerate(dataloader):
            if i >= eval_iters:
                break
            x = x.to(device)
            y = y.to(device)
            _, loss = model(x, y)
            losses.append(loss.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MiniGPT on Tiny Shakespeare")
    parser.add_argument("--data_path", type=str, default="data/tiny_shakespeare.txt")
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/minigpt.pt")
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_embd", type=int, default=256)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--max_iters", type=int, default=5000)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--eval_iters", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prompt", type=str, default="To be, or not to be")
    parser.add_argument("--generate_tokens", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(42)

    data_path = Path(args.data_path)
    download_tiny_shakespeare(data_path)
    text = load_text_file(data_path)

    tokenizer, train_dataset, val_dataset = build_dataset_from_text(
        text,
        block_size=args.block_size,
        split_ratio=0.9,
    )

    train_loader = build_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = build_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_iters=args.max_iters,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
    )

    device = torch.device(config.device)
    model = MiniGPT(config).to(device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, betas=config.betas, weight_decay=config.weight_decay)

    start_iter = 0
    checkpoint_path = Path(args.checkpoint_path)
    if args.resume and checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_iter = int(checkpoint.get("step", 0))

    print(f"Parameters: {count_parameters(model):,}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Device: {device}")

    model.train()
    train_iter = iter(train_loader)
    for step in tqdm(range(start_iter, config.max_iters), desc="training"):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        if (step + 1) % config.eval_interval == 0:
            val_loss = estimate_loss(model, val_loader, device, config.eval_iters)
            print(f"step {step + 1}: train_loss={loss.item():.4f} val_loss={val_loss:.4f}")

        if (step + 1) % args.save_every == 0:
            save_checkpoint(
                checkpoint_path,
                {
                    "step": step + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config.__dict__,
                    "tokenizer": {
                        "special_tokens": tokenizer.special_tokens,
                        "stoi": tokenizer.stoi,
                    },
                },
            )

    save_checkpoint(
        checkpoint_path,
        {
            "step": config.max_iters,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config.__dict__,
            "tokenizer": {
                "special_tokens": tokenizer.special_tokens,
                "stoi": tokenizer.stoi,
            },
        },
    )

    sample = generate_text(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.generate_tokens,
        temperature=0.9,
        top_k=40,
        greedy=False,
        device=device,
    )
    print("\n=== Sample Generation ===\n")
    print(sample)


if __name__ == "__main__":
    main()
