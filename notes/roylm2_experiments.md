# RoyLM-2 experiments

A log for comparing configs and runs. Validation perplexity (`exp(val_loss)`)
is the headline number; a uniform guess over the 8,192-token vocab is 8,192.

Each run's CSV lives at `logs/<name>.csv` and can be plotted with
`python -m roylm.visualize` (writes `viz_loss.png`).

## Template

```
### <name> — YYYY-MM-DD
- Config:    configs/<file>.py
- Model:     <params>  (block, n_embd, n_layer, n_head, bias)
- Data:      <train/val tokens>, vocab 8192
- Schedule:  lr <peak>->.<min>, warmup <n>, cosine to <lr_decay_iters>, max_iters <n>
- Batch:     <batch> x <accum> = <effective>
- Result:    best val loss <x> / perplexity <x> at iter <n>
- Wall:      <time> on <device>
- Notes:     <observations, comparisons>
```

## Runs

### roylm-2 (demonstration) — 2026-06-05
- Config:    configs/roylm2_pretrain.py, capped at `--max-iters 2000`
- Model:     17.50M params (block 512, n_embd 384, 8 layers, 8 heads, bias=False)
- Data:      48.24M train / 4.67M val tokens, vocab 8,192
- Schedule:  lr 3e-4 -> 3e-5, warmup 500, cosine over 20,000, run to 2,000
- Batch:     8 x 4 = 32 effective (16,384 tokens/step)
- Result:    best val loss 2.2195 / perplexity 9.20 at iter 2,000 (still descending)
- Val ppl curve: 8740 (0) -> 32.7 (500) -> 15.5 (1000) -> 11.1 (1500) -> 9.20 (2000)
- Wall:      ~42 min on Apple Silicon (MPS), ~16K tokens/sec
- Notes:     A partial run (2,000 / 20,000) to exercise the full pipeline and
             produce the README curve + samples. Train and val tracked almost
             exactly -- no overfitting yet. For comparison, RoyLM-1 at iter 2,000
             was 4.08 bits/token; RoyLM-2 here is 3.20. Resume to finish:
             `python -m roylm.train --config configs/roylm2_pretrain.py \
                  --resume checkpoints/roylm-2/best.pt`

## Things to compare

- **Model size**: `roylm2_small` (6.9M) vs `roylm2_pretrain` (17.5M) on the same
  data — how much does val perplexity improve, and how much slower per iter?
- **Context length**: 256 vs 512 — memory use and tokens/sec.
- **LR schedule**: this run (cosine) vs RoyLM-1's constant LR — RoyLM-1 plateaued
  at val ppl ~6.4; does cosine decay push lower?
- **Overfitting**: watch the train/val gap as iterations grow past a few epochs.
