"""RoyLM-2 pretraining config -- the serious small run (~25M params).

Load it with:
    python -m roylm.train --config configs/roylm2_pretrain.py
"""
from roylm.config import Config, ModelConfig, TrainConfig

config = Config(
    name="roylm-2",
    model=ModelConfig(
        vocab_size=8192,
        block_size=512,
        n_layer=8,
        n_head=8,
        n_embd=384,
        dropout=0.1,
        bias=False,
    ),
    train=TrainConfig(
        batch_size=8,
        gradient_accumulation_steps=4,   # effective batch = 32 sequences
        learning_rate=3e-4,
        min_lr=3e-5,
        weight_decay=0.1,
        grad_clip=1.0,
        warmup_iters=500,
        max_iters=20000,
        lr_decay_iters=20000,
        eval_interval=500,
        eval_iters=100,
        sample_interval=1000,
        checkpoint_interval=5000,
        log_interval=10,
    ),
)
