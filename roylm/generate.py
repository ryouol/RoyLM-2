"""Interactive prompting for RoyLM-2 -- type text and watch it continue.

    python -m roylm.generate

Loads the model + tokenizer once so you can iterate quickly. Slash-commands
tweak sampling on the fly:
    /temp 0.8   /topk 50   /topp 0.9   /reppen 1.2   /tokens 200
    /settings   /help   /quit
"""
import argparse

import torch

from . import checkpoint as ckpt_io
from .config import Config
from .tokenizer import BPETokenizer
from .utils import get_device

HELP = """commands:
  /temp X     temperature (e.g. 0.8)
  /topk X     top-k (0 disables)
  /topp X     top-p / nucleus (off to disable)
  /reppen X   repetition penalty (1.0 = off, try 1.2)
  /tokens X   new tokens to generate
  /settings   show settings   /help   /quit"""


def show(s):
    print(f"  temp={s['temperature']} topk={s['top_k']} topp={s['top_p']} "
          f"reppen={s['repetition_penalty']} tokens={s['tokens']}")


def handle(line, s):
    parts = line[1:].split()
    cmd = parts[0].lower() if parts else ""
    arg = parts[1] if len(parts) > 1 else None
    if cmd in ("quit", "q", "exit"):
        return False
    if cmd in ("help", "h", "?"):
        print(HELP)
    elif cmd in ("settings", "s"):
        show(s)
    elif cmd == "temp" and arg:
        s["temperature"] = float(arg); show(s)
    elif cmd in ("topk", "k") and arg:
        s["top_k"] = int(arg); show(s)
    elif cmd in ("topp", "p") and arg:
        s["top_p"] = None if arg.lower() in ("off", "none", "0") else float(arg); show(s)
    elif cmd in ("reppen", "rep") and arg:
        s["repetition_penalty"] = float(arg); show(s)
    elif cmd in ("tokens", "n") and arg:
        s["tokens"] = int(arg); show(s)
    else:
        print(f"  unknown command: /{cmd}  (try /help)")
    return True


def main():
    defaults = Config()
    ap = argparse.ArgumentParser(description="Interactive RoyLM-2")
    ap.add_argument("--checkpoint", default=defaults.best_ckpt)
    args = ap.parse_args()

    device = get_device()
    try:
        ck = ckpt_io.load(args.checkpoint, device)
    except FileNotFoundError:
        raise SystemExit(f"No checkpoint at {args.checkpoint}.\n"
                         "Train one first:  python -m roylm.train --config configs/roylm2_pretrain.py")
    model = ckpt_io.build_model(ck, device)
    tok = BPETokenizer.load(ckpt_io.resolve_tokenizer_path(ck, args.checkpoint, defaults.tokenizer_path))

    s = {"temperature": 0.8, "top_k": 50, "top_p": None, "repetition_penalty": 1.0, "tokens": 200}
    print(f"RoyLM-2 ready: {model.num_params() / 1e6:.1f}M params, ctx {model.config.block_size}, "
          f"device {device}" + (f", iter {ck['iter_num']}" if "iter_num" in ck else ""))
    print("It CONTINUES text; it does not answer questions. /help for commands, Ctrl-C to quit.\n")

    while True:
        try:
            text = input("you > ")
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        if not text.strip():
            continue
        if text.startswith("/"):
            if not handle(text, s):
                print("bye")
                break
            continue
        ids = tok.encode(text) or [tok.eot_id]
        x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
        top_k = s["top_k"] if s["top_k"] and s["top_k"] > 0 else None
        y = model.generate(x, s["tokens"], temperature=s["temperature"], top_k=top_k,
                           top_p=s["top_p"], repetition_penalty=s["repetition_penalty"],
                           eos_token_id=tok.eot_id)
        print("roylm-2 >", tok.decode(y[0].tolist()), "\n")


if __name__ == "__main__":
    main()
