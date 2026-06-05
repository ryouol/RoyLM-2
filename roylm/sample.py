"""Generate text from a trained RoyLM-2 checkpoint (one-shot).

    python -m roylm.sample --checkpoint checkpoints/roylm-2/best.pt \
        --prompt "Once upon a time" --temperature 0.8 --top_k 50 --max_new_tokens 300

RoyLM-2 is a base language model: it continues text, it does not answer questions.
"""
import argparse

import torch

from . import checkpoint as ckpt_io
from .config import Config
from .tokenizer import BPETokenizer
from .utils import get_device, set_seed


def main():
    defaults = Config()
    ap = argparse.ArgumentParser(description="Sample from RoyLM-2")
    ap.add_argument("--checkpoint", default=defaults.best_ckpt)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max_new_tokens", "--max-new-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", "--top-k", type=int, default=50, help="0 disables")
    ap.add_argument("--top_p", "--top-p", type=float, default=None, help="nucleus, e.g. 0.9")
    ap.add_argument("--repetition_penalty", "--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--num_samples", "--num-samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    device = get_device()
    set_seed(args.seed)

    ck = ckpt_io.load(args.checkpoint, device)  # inference: weights_only=True
    model = ckpt_io.build_model(ck, device)
    tok_path = ckpt_io.resolve_tokenizer_path(ck, args.checkpoint, defaults.tokenizer_path)
    tok = BPETokenizer.load(tok_path)

    top_k = args.top_k if args.top_k and args.top_k > 0 else None
    ids = tok.encode(args.prompt) or [tok.eot_id]
    x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]

    for _ in range(args.num_samples):
        y = model.generate(
            x, args.max_new_tokens,
            temperature=args.temperature,
            top_k=top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            eos_token_id=tok.eot_id,
        )
        print("=" * 64)
        print(tok.decode(y[0].tolist()))
    print("=" * 64)


if __name__ == "__main__":
    main()
