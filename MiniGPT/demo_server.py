"""Local HTTP server for the MiniGPT browser demo.

This server makes the HTML interface talk to the real trained PyTorch model.
It serves the static demo page and exposes a JSON endpoint:

    POST /generate

Request body example:
{
  "prompt": "To be, or not to be",
  "temperature": 0.9,
  "top_k": 40,
  "greedy": false,
  "max_new_tokens": 120
}

Why this file exists
--------------------
Browsers block many file:// fetch patterns, so the cleanest educational setup is
to serve both the HTML interface and the model API from one local origin.

The implementation uses only the Python standard library plus the project's own
PyTorch modules, which keeps the project aligned with the no-framework goal.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch

from config import GPTConfig
from generate import generate_text
from model import MiniGPT
from tokenizer import CharTokenizer
from utils import load_checkpoint


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT_DIR / "checkpoints" / "minigpt.pt"


@lru_cache(maxsize=1)
def load_model_bundle(checkpoint_path_str: str):
    checkpoint_path = Path(checkpoint_path_str)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run train.py first to create checkpoints/minigpt.pt."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    return model, tokenizer, device


class DemoRequestHandler(BaseHTTPRequestHandler):
    checkpoint_path = str(DEFAULT_CHECKPOINT)

    def _send_json(self, status_code: int, payload: dict) -> None:
        response = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, format, *args):  # noqa: A003
        return

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        route = parsed.path
        if route == "/":
            route = "/interface.html"

        file_path = ROOT_DIR / route.lstrip("/")
        if file_path.is_file() and file_path.suffix in {".html", ".css", ".js"}:
            content_type = {
                ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
            }[file_path.suffix]
            data = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/generate":
            self._send_json(404, {"error": "Not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8") or "{}")

            prompt = str(payload.get("prompt", "")).strip()
            if not prompt:
                raise ValueError("Prompt cannot be empty")

            max_new_tokens = int(payload.get("max_new_tokens", 120))
            temperature = float(payload.get("temperature", 0.9))
            top_k_value = payload.get("top_k", 40)
            top_k = None if top_k_value in (None, "", 0) else int(top_k_value)
            greedy = bool(payload.get("greedy", False))

            model, tokenizer, device = load_model_bundle(self.checkpoint_path)
            output_text = generate_text(
                model,
                tokenizer,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                greedy=greedy,
                device=device,
            )

            self._send_json(
                200,
                {
                    "prompt": prompt,
                    "output": output_text,
                    "device": str(device),
                    "checkpoint": self.checkpoint_path,
                },
            )
        except Exception as exc:  # keep the demo readable and error-visible
            self._send_json(400, {"error": str(exc)})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MiniGPT demo server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    DemoRequestHandler.checkpoint_path = args.checkpoint
    server = ThreadingHTTPServer((args.host, args.port), DemoRequestHandler)
    print(f"MiniGPT demo server running at http://{args.host}:{args.port}")
    print(f"Using checkpoint: {args.checkpoint}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
