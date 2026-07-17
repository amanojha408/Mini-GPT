# MiniGPT from Scratch

MiniGPT is a production-quality educational implementation of a GPT-style causal language model built entirely from scratch in PyTorch.

## What this project teaches

- character-level tokenization
- vocabulary building
- next-token dataset preparation
- token and positional embeddings
- scaled dot-product attention
- causal masking
- multi-head self-attention
- feed-forward networks
- residual connections
- layer normalization
- stacked Transformer decoder blocks
- language-model loss
- AdamW optimization
- autoregressive text generation

## Project structure

- `tokenizer.py` - character tokenizer and vocabulary persistence
- `dataset.py` - language-model dataset and batching utilities
- `embedding.py` - token embeddings
- `positional_encoding.py` - learned positional embeddings
- `attention.py` - scaled dot-product attention and multi-head causal attention
- `feed_forward.py` - Transformer feed-forward network
- `transformer_block.py` - decoder block with residual paths and layer norm
- `model.py` - complete MiniGPT model
- `train.py` - Tiny Shakespeare training script
- `generate.py` - generation helpers for greedy, temperature, and top-k decoding
- `config.py` - model and training configuration
- `utils.py` - seeds, checkpointing, and helper functions
- `checkpoints/` - saved model checkpoints
- `data/` - dataset files
- `notebooks/` - exploratory notebooks

## How it works

The model learns to predict the next character in a sequence. During training, the input and target are shifted by one token:

- input: `x = [t_0, t_1, ..., t_{T-1}]`
- target: `y = [t_1, t_2, ..., t_T]`

The Transformer block uses causal self-attention so each position can only attend to earlier positions.

## Quick start

Install dependencies:

```bash
pip install torch numpy matplotlib tqdm jupyter
```

Train on Tiny Shakespeare:

```bash
python train.py
```

Start the local demo server and open the HTML interface in your browser:

```bash
python demo_server.py --port 8000
```

Then visit:

```text
http://127.0.0.1:8000
```

If you want a terminal-based demo instead of the browser version, run:

```bash
python demo.py --prompt "To be, or not to be" --max_new_tokens 120
```

## Browser interface

The file [interface.html](interface.html) gives you a simple HTML/CSS demo where you can type a prompt and see a generated output panel.

It is designed for presentation and LinkedIn screenshots:

- prompt input box
- output panel
- decoding controls
- clean visual flow showing prompt -> model -> output

To use it:
1. Open [interface.html](interface.html) in your browser.
2. Type any prompt.
3. Click Generate Output.
4. Copy the result for a screenshot or post.

The browser UI is connected to a small local API, so the prompt box now talks to the real trained MiniGPT checkpoint.

## Notes

- This project does not use HuggingFace GPT models.
- It does not use `transformers`, `GPT2Model`, `GPT2LMHeadModel`, `AutoModel`, or `AutoTokenizer`.
- The implementation is intentionally explicit so every step can be studied.

## Recommended next step

Open the notebook in `notebooks/` and walk through the modules in order:
1. tokenizer
2. dataset
3. embeddings
4. attention
5. full model
6. training and generation
