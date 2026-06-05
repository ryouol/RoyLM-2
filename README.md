# RoyLM-2

RoyLM-2 is a small pretrained decoder-only Transformer language model trained
from scratch on a tokenized natural-language corpus. Unlike
[RoyLM-0](https://github.com/ryouol/RoyLM-0) and
[RoyLM-1](https://github.com/ryouol/RoyLM-1), RoyLM-2 focuses on the full LLM
**pretraining pipeline**: tokenizer training, scalable data preparation,
checkpointing + resume, learning-rate scheduling, evaluation, and experiment
tracking.

It is not instruction-tuned and not a chatbot. It is a base language model: it
continues text in the style of its training data (TinyStories), one token at a
time.

## Visualizations

Generated with `python -m roylm.visualize` from a **2,000-iteration
demonstration run** (10% of the planned 20,000 — resume to finish).

![Training loss vs iteration](viz_loss.png)

![P(next token) after a prompt](viz_nexttoken.png)

![Per-head attention](viz_attention.png)

![Learned token embeddings projected to 2D](viz_embeddings.png)

## What changed from RoyLM-1

| | RoyLM-1 | RoyLM-2 |
| --- | --- | --- |
| Parameters | 5.85M | **17.5M** |
| Vocabulary | 4,096 | 8,192 (byte-level BPE) |
| Context length | 256 | 512 |
| `n_embd` / `n_layer` / `n_head` | 256 / 6 / 8 | 384 / 8 / 8 |
| Bias in Linear/LayerNorm | yes | no (GPT-2 style) |
| Learning rate | constant 3e-4 | **warmup + cosine decay** (3e-4 → 3e-5) |
| Effective batch | 16 | **32** (8 × 4 gradient accumulation) |
| Weight decay | none | 0.1 (matrices only) |
| Checkpointing | best only | **best / last / periodic + resume** |
| Logging | stdout | stdout **+ CSV** (loss, lr, tokens/sec) |
| Sampling | temp / top-k / top-p | + **repetition penalty** |
| Tooling | train / sample | + `evaluate.py`, `visualize.py`, config system |

The transformer is the RoyLM-0/1 architecture, scaled up. The real story of
RoyLM-2 is the **engineering pipeline** around it.

## Model Stats

### Architecture

| Stat | Value |
| --- | --- |
| Type | Decoder-only transformer (GPT) |
| Parameters | **17.50M** (17.31M non-embedding) |
| Layers (`n_layer`) | 8 |
| Attention heads (`n_head`) | 8 |
| Embedding width (`n_embd`) | 384 |
| Head size | 48 |
| Context length (`block_size`) | 512 tokens |
| Vocabulary | 8,192 (byte-level BPE) |
| Dropout | 0.1 |
| Bias | none (Linear & LayerNorm) |
| Weight tying | input embedding = output head |

### Training Setup

| Stat | Value |
| --- | --- |
| Dataset | TinyStories (200 MB slice) |
| Train / val tokens | 48.24M / 4.67M |
| Effective batch | 32 sequences (8 × 4 gradient accumulation) |
| Sequence length | 512 tokens |
| Optimizer | AdamW (β = 0.9 / 0.95, weight decay 0.1) |
| LR schedule | 500-step warmup → cosine decay to 3e-5 |
| Peak learning rate | 3e-4 |
| Gradient clipping | 1.0 |
| Max iterations | 20,000 |
| Hardware | Apple Silicon GPU (MPS) |

### Validation Benchmark

Measured from the checkpoint after a **2,000-iter demonstration run** (10% of the
planned 20,000 — resume to finish). Perplexity is `exp(val_loss)`; a uniform
guess over the 8,192-token vocab has perplexity 8,192.

| Metric | Random baseline | RoyLM-2 (2k / 20k) |
| --- | ---: | ---: |
| Cross-entropy loss (val) | 9.01 | **2.22** |
| Perplexity (`e^loss`) | 8192 | **9.20** |
| Bits per token | 13.0 | **3.20** |

Validation tracked training almost exactly (see the loss curve) — no overfitting
yet — and the curve was still descending steeply at iteration 2,000, so the full
20,000-iter run will go considerably lower.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## The pipeline

```bash
# 1. Data: download TinyStories text (defaults to a ~200 MB train slice)
python data/tinystories/download.py

# 2. Train the byte-level BPE tokenizer (vocab 8192) -> tokenizer.json
python data/tinystories/train_tokenizer.py

# 3. Encode text into token ids -> train.bin, val.bin, meta.json
python data/tinystories/prepare.py

# 4. Train (config-driven). Effective batch 32 via gradient accumulation.
python -m roylm.train --config configs/roylm2_pretrain.py

# 4b. Resume a run from a checkpoint (the headline RoyLM-2 feature)
python -m roylm.train --config configs/roylm2_pretrain.py --resume checkpoints/roylm-2/best.pt

# 5. Evaluate: loss, perplexity, parameter count, context, vocab
python -m roylm.evaluate --checkpoint checkpoints/roylm-2/best.pt

# 6. Generate text
python -m roylm.sample --checkpoint checkpoints/roylm-2/best.pt \
    --prompt "Once upon a time" --temperature 0.8 --top_k 50 --max_new_tokens 300
python -m roylm.generate          # interactive REPL

# 7. Plots (loss curve + next-token / attention / embeddings)
python -m roylm.visualize
```

## Config system

Experiments are plain Python files in `configs/` that build a `Config` object;
`--config` selects one. Each run's `name` gives it isolated checkpoints, samples,
and a CSV log, so experiments never clobber each other.

```bash
python -m roylm.train --config configs/roylm2_pretrain.py   # 17.5M, the real run
python -m roylm.train --config configs/roylm2_small.py      # 6.9M, fast iteration
```

Training writes a CSV at `logs/<name>.csv` (`iter, train_loss, val_loss, lr,
tokens_per_sec`) — plot it directly or with `roylm.visualize`.

## Project Layout

```
configs/
  roylm2_pretrain.py   the serious 17.5M run
  roylm2_small.py      smaller/faster variant for quick experiments
roylm/
  config.py            config schema + derived paths
  model.py             decoder-only GPT (bias toggle, weight-decay groups)
  tokenizer.py         byte-level BPE wrapper
  train.py             warmup+cosine LR, grad accumulation, checkpoint/resume, CSV log
  sample.py            one-shot generation (temp / top-k / top-p / repetition penalty)
  generate.py          interactive REPL
  evaluate.py          loss / perplexity / model facts
  checkpoint.py        save/load (resume vs inference)
  utils.py             device, seed, LR schedule, CSV logger
  visualize.py         loss curve + next-token / attention / embedding plots
data/tinystories/      download.py, train_tokenizer.py, prepare.py (+ generated artifacts)
checkpoints/<name>/    best.pt, last.pt, ckpt_<iter>.pt
samples/<name>/        iter_<n>.txt generated during training
logs/<name>.csv        experiment log
notes/                 experiment notes
```

Downloaded text, tokenizer, `.bin` files, checkpoints, logs, and generated
samples are gitignored. Visualization PNGs are kept so they render here.

## RoyLM roadmap

- **RoyLM-0** — character-level GPT on Tiny Shakespeare. *Understand GPT internals.*
- **RoyLM-1** — BPE token-level GPT on TinyStories. *Understand tokenization + next-token prediction.*
- **RoyLM-2** — small but real pretraining pipeline. *Learn the ML engineering around training.* (this repo)
- **RoyLM-3** — instruction tuning / chat format.
- **RoyLM-4** — RAG, tool use, agents.
- **RoyLM-5** — inference optimization (KV cache, quantization, Metal/C++).
