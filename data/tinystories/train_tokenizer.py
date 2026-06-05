"""Train the byte-level BPE tokenizer for RoyLM-2 (vocab 8192) -> tokenizer.json.

    python data/tinystories/train_tokenizer.py
    python data/tinystories/train_tokenizer.py --vocab-size 16384
"""
import argparse
import os
import pathlib
import sys

# make the `roylm` package importable when run as a plain script
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from roylm.config import Config, ModelConfig
from roylm.tokenizer import BPETokenizer


def main():
    cfg = Config()
    ap = argparse.ArgumentParser(description="Train the RoyLM-2 BPE tokenizer")
    ap.add_argument("--vocab-size", "--vocab_size", type=int, default=ModelConfig().vocab_size)
    ap.add_argument("--out", default=cfg.tokenizer_path)
    args = ap.parse_args()

    files = [p for p in (cfg.train_txt, cfg.val_txt) if os.path.exists(p)]
    if not files:
        raise SystemExit("No TinyStories text found. Run download.py first.")

    print(f"training byte-level BPE (target vocab {args.vocab_size}) on:")
    for p in files:
        print(f"  {os.path.relpath(p)} ({os.path.getsize(p) / 1e6:.1f} MB)")

    tok = BPETokenizer.train(files, args.vocab_size, save_path=args.out)
    print(f"final vocab size: {tok.vocab_size}")
    print(f"saved tokenizer -> {os.path.relpath(args.out)}")

    demo = "Once upon a time, there was a little robot who loved to paint."
    ids = tok.encode(demo)
    print(f"\ndemo: {demo!r}")
    print(f"  {len(demo)} chars -> {len(ids)} tokens")
    print(f"  round trip: {tok.decode(ids)!r}")


if __name__ == "__main__":
    main()
