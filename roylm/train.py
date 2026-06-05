"""Train RoyLM-2 with a real pretraining loop.

    python -m roylm.train --config configs/roylm2_pretrain.py
    python -m roylm.train --config configs/roylm2_pretrain.py --resume checkpoints/roylm-2/best.pt

What this loop does that RoyLM-0/1 did not:
  - learning-rate warmup + cosine decay
  - weight decay (on matrices only) and gradient clipping
  - gradient accumulation (train a bigger effective batch than fits in memory)
  - checkpoint saving (best/last/periodic) and resuming
  - CSV experiment log (iter, train_loss, val_loss, lr, tokens_per_sec)
  - periodic generated samples written to samples/<name>/iter_<n>.txt
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from . import checkpoint as ckpt_io
from .model import GPT
from .tokenizer import BPETokenizer
from .utils import CSVLogger, format_time, get_device, get_lr, human, load_config, set_seed


def parse_args():
    ap = argparse.ArgumentParser(description="Train RoyLM-2")
    ap.add_argument("--config", required=True, help="path to a config file, e.g. configs/roylm2_pretrain.py")
    ap.add_argument("--resume", default=None, help="checkpoint path to resume from")
    ap.add_argument("--max-iters", type=int, default=None, help="override max_iters")
    ap.add_argument("--device", default=None, help="override device (mps/cuda/cpu)")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.max_iters is not None:
        cfg.train.max_iters = args.max_iters

    tc, mc = cfg.train, cfg.model
    device = args.device or get_device()
    set_seed(tc.seed)
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    os.makedirs(cfg.samples_dir, exist_ok=True)
    print(f"run '{cfg.name}'  |  device {device}")

    if not (os.path.exists(cfg.train_bin) and os.path.exists(cfg.val_bin)):
        raise SystemExit(
            "train.bin/val.bin not found. Run the data pipeline first:\n"
            "  python data/tinystories/download.py\n"
            "  python data/tinystories/train_tokenizer.py\n"
            "  python data/tinystories/prepare.py"
        )

    train_data = np.memmap(cfg.train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(cfg.val_bin, dtype=np.uint16, mode="r")
    print(f"data: {len(train_data):,} train / {len(val_data):,} val tokens")

    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - mc.block_size, (tc.batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + mc.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + mc.block_size].astype(np.int64)) for i in ix])
        return x.to(device), y.to(device)

    # the tokenizer (recorded in meta.json) is the source of truth for vocab size
    if os.path.exists(cfg.meta_path):
        with open(cfg.meta_path) as f:
            meta_vocab = json.load(f).get("vocab_size")
        if meta_vocab and meta_vocab != mc.vocab_size:
            print(f"note: vocab_size {mc.vocab_size} -> {meta_vocab} (from tokenizer/meta.json)")
            mc.vocab_size = meta_vocab

    model = GPT(mc).to(device)
    optimizer = model.configure_optimizers(tc.weight_decay, tc.learning_rate, (tc.beta1, tc.beta2))
    print(f"model: {human(model.num_params())} params "
          f"(block {mc.block_size}, vocab {mc.vocab_size}, "
          f"{mc.n_layer}L/{mc.n_head}H/{mc.n_embd}d, bias={mc.bias})")
    print(f"effective batch: {tc.batch_size} x {tc.gradient_accumulation_steps} "
          f"= {tc.batch_size * tc.gradient_accumulation_steps} sequences "
          f"({tc.batch_size * tc.gradient_accumulation_steps * mc.block_size:,} tokens/step)")

    iter_num, best_val = 0, float("inf")
    if args.resume:
        print(f"resuming from {args.resume}")
        ck = ckpt_io.load(args.resume, device, with_optimizer=True)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        iter_num = ck["iter_num"]
        best_val = ck["best_val_loss"]
        print(f"  resumed at iter {iter_num} (best val {best_val:.4f})")

    tok = BPETokenizer.load(cfg.tokenizer_path) if os.path.exists(cfg.tokenizer_path) else None
    logger = CSVLogger(cfg.log_csv, ["iter", "train_loss", "val_loss", "lr", "tokens_per_sec"])

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ("train", "val"):
            losses = torch.zeros(tc.eval_iters)
            for k in range(tc.eval_iters):
                x, y = get_batch(split)
                _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    @torch.no_grad()
    def write_sample(it):
        if tok is None:
            return
        model.eval()
        ids = tok.encode(tc.sample_prompt) or [tok.eot_id]
        x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
        y = model.generate(x, tc.sample_tokens, temperature=0.8, top_k=200, eos_token_id=tok.eot_id)
        model.train()
        text = tok.decode(y[0].tolist())
        with open(os.path.join(cfg.samples_dir, f"iter_{it:06d}.txt"), "w") as f:
            f.write(f"# iter {it}  prompt={tc.sample_prompt!r}\n\n{text}\n")
        return text

    tokens_per_step = tc.batch_size * tc.gradient_accumulation_steps * mc.block_size
    t_start = time.time()
    tok_per_sec = 0.0
    model.train()

    for it in range(iter_num, tc.max_iters + 1):
        lr = get_lr(it, tc.learning_rate, tc.min_lr, tc.warmup_iters, tc.lr_decay_iters)
        for g in optimizer.param_groups:
            g["lr"] = lr

        # --- evaluation / checkpoint / sample ---
        if it % tc.eval_interval == 0:
            losses = estimate_loss()
            ppl = math.exp(losses["val"])
            print(f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| ppl {ppl:6.2f} | lr {lr:.2e} | {tok_per_sec:,.0f} tok/s | {format_time(time.time() - t_start)}")
            logger.log({"iter": it, "train_loss": f"{losses['train']:.4f}",
                        "val_loss": f"{losses['val']:.4f}", "lr": f"{lr:.6f}",
                        "tokens_per_sec": f"{tok_per_sec:.0f}"})
            ckpt_io.save(os.path.join(cfg.ckpt_dir, "last.pt"), model, optimizer, cfg, it, best_val)
            if losses["val"] < best_val or tc.always_save_checkpoint:
                best_val = min(best_val, losses["val"])
                ckpt_io.save(cfg.best_ckpt, model, optimizer, cfg, it, best_val)
                print(f"  -> saved best.pt (val {losses['val']:.4f}, ppl {ppl:.2f})")
            if it > 0 and it % tc.checkpoint_interval == 0:
                ckpt_io.save(cfg.iter_ckpt(it), model, optimizer, cfg, it, best_val)

        if it % tc.sample_interval == 0:
            text = write_sample(it)
            if text:
                print(f"  sample: {text.replace(chr(10), ' ')[:200]} ...")

        if it == tc.max_iters:
            break

        # --- one optimization step (with gradient accumulation) ---
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        lossf = 0.0
        for micro in range(tc.gradient_accumulation_steps):
            x, y = get_batch("train")
            _, loss = model(x, y)
            lossf = loss.item()
            (loss / tc.gradient_accumulation_steps).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        optimizer.step()
        if device == "mps":
            torch.mps.synchronize()
        dt = time.time() - t0
        tok_per_sec = tokens_per_step / dt if dt > 0 else 0.0

        if it % tc.log_interval == 0:
            print(f"  iter {it:5d} | loss {lossf:.4f} | lr {lr:.2e} "
                  f"| {tok_per_sec:,.0f} tok/s | {dt * 1000:.0f} ms/iter")

    print(f"done. best val loss {best_val:.4f} (ppl {math.exp(best_val):.2f}) "
          f"in {format_time(time.time() - t_start)}")


if __name__ == "__main__":
    main()
