"""Encode TinyStories text into token-id arrays: train.bin, val.bin, meta.json.

    python data/tinystories/prepare.py

Each story is encoded and terminated with <|endoftext|>. Ids are written as
uint16 (vocab 8192 fits under 65,536), which train.py memory-maps.
"""
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from roylm.config import Config, EOT_TOKEN
from roylm.tokenizer import BPETokenizer


def read_stories(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if EOT_TOKEN in text:
        return [s for s in text.split(EOT_TOKEN) if s.strip()]
    return [text]


def write_bin(tok, stories, bin_path):
    n = 0
    with open(bin_path, "wb") as out:
        for s in stories:
            ids = tok.encode(s)
            ids.append(tok.eot_id)
            np.asarray(ids, dtype=np.uint16).tofile(out)
            n += len(ids)
    return n


def main():
    cfg = Config()
    if not os.path.exists(cfg.tokenizer_path):
        raise SystemExit("No tokenizer.json. Run train_tokenizer.py first.")
    if not os.path.exists(cfg.train_txt):
        raise SystemExit("No TinyStories text found. Run download.py first.")

    tok = BPETokenizer.load(cfg.tokenizer_path)
    assert tok.vocab_size <= 65536, "vocab too large for uint16 storage"

    sample = "Once upon a time, there was a cat who liked to nap."
    assert tok.decode(tok.encode(sample)) == sample, "encode/decode round trip failed"
    print("encode/decode round trip OK")

    train_stories = read_stories(cfg.train_txt)
    if os.path.exists(cfg.val_txt):
        val_stories = read_stories(cfg.val_txt)
    else:
        cut = max(1, int(len(train_stories) * 0.1))
        val_stories, train_stories = train_stories[-cut:], train_stories[:-cut]
    print(f"stories: {len(train_stories):,} train / {len(val_stories):,} val")

    n_train = write_bin(tok, train_stories, cfg.train_bin)
    print(f"train: {n_train:,} tokens -> {os.path.relpath(cfg.train_bin)}")
    n_val = write_bin(tok, val_stories, cfg.val_bin)
    print(f"val:   {n_val:,} tokens -> {os.path.relpath(cfg.val_bin)}")

    with open(cfg.meta_path, "w") as f:
        json.dump({"vocab_size": tok.vocab_size, "eot_id": tok.eot_id,
                   "tokenizer_path": os.path.relpath(cfg.tokenizer_path)}, f, indent=2)
    print(f"wrote meta -> {os.path.relpath(cfg.meta_path)}")


if __name__ == "__main__":
    main()
