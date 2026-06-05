"""A smaller / faster RoyLM-2 config for quick local experiments.

Same 8,192-token data as the full run, but a smaller model, shorter context,
and fewer iterations -- useful for iterating on the pipeline or comparing
configs. It writes to its own checkpoints/samples/logs (name = roylm-2-small),
so it never clobbers the real run.

    python -m roylm.train --config configs/roylm2_small.py
"""
from roylm.config import Config, ModelConfig, TrainConfig

config = Config(
    name="roylm-2-small",
    model=ModelConfig(
        vocab_size=8192,
        block_size=256,
        n_layer=6,
        n_head=8,
        n_embd=256,
        dropout=0.1,
        bias=False,
    ),
    train=TrainConfig(
        batch_size=16,
        gradient_accumulation_steps=1,
        learning_rate=3e-4,
        min_lr=3e-5,
        warmup_iters=200,
        max_iters=5000,
        lr_decay_iters=5000,
        eval_interval=250,
        eval_iters=100,
        sample_interval=500,
        checkpoint_interval=2500,
        log_interval=10,
    ),
)
