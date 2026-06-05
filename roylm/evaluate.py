"""Evaluate a RoyLM-2 checkpoint: loss, perplexity, and model facts.

    python -m roylm.evaluate --checkpoint checkpoints/roylm-2/best.pt
"""
import argparse
import math
import os

import numpy as np
import torch

from . import checkpoint as ckpt_io
from .config import Config
from .utils import get_device, human


def main():
    defaults = Config()
    ap = argparse.ArgumentParser(description="Evaluate RoyLM-2")
    ap.add_argument("--checkpoint", default=defaults.best_ckpt)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--eval_iters", "--eval-iters", type=int, default=200)
    ap.add_argument("--batch_size", "--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = get_device()
    ck = ckpt_io.load(args.checkpoint, device)
    model = ckpt_io.build_model(ck, device)
    mc = model.config

    bin_path = defaults.val_bin if args.split == "val" else defaults.train_bin
    if not os.path.exists(bin_path):
        raise SystemExit(f"{bin_path} not found -- run the data pipeline first.")
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")

    losses = []
    with torch.no_grad():
        for _ in range(args.eval_iters):
            ix = torch.randint(len(data) - mc.block_size, (args.batch_size,))
            x = torch.stack([torch.from_numpy(data[i:i + mc.block_size].astype(np.int64)) for i in ix]).to(device)
            y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + mc.block_size].astype(np.int64)) for i in ix]).to(device)
            _, loss = model(x, y)
            losses.append(loss.item())
    avg = sum(losses) / len(losses)

    print(f"checkpoint:      {args.checkpoint}")
    print(f"trained iters:   {ck.get('iter_num', '?')}")
    print(f"{args.split} loss:        {avg:.4f}")
    print(f"perplexity:      {math.exp(avg):.2f}")
    print(f"parameters:      {human(model.num_params())}")
    print(f"context length:  {mc.block_size}")
    print(f"vocab size:      {mc.vocab_size}")


if __name__ == "__main__":
    main()
