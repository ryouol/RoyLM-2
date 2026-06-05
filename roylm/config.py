"""Configuration schema for RoyLM-2.

The dataclasses here are the *schema*; concrete experiments live in `configs/`
(e.g. `configs/roylm2_pretrain.py`) and are loaded by name with
`--config configs/roylm2_pretrain.py`. Derived file paths (data, checkpoints,
samples, logs) are computed from the repo root and the run `name`.
"""
import os
from dataclasses import dataclass, field

# .../RoyLM-2  (parent of the roylm/ package)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EOT_TOKEN = "<|endoftext|>"  # story / document separator


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False  # bias in Linear/LayerNorm layers (GPT-2 style is False)


@dataclass
class TrainConfig:
    # batch / accumulation -- effective batch = batch_size * gradient_accumulation_steps
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    # optimizer
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    # schedule
    warmup_iters: int = 500
    max_iters: int = 20000
    lr_decay_iters: int = 20000  # cosine decays to min_lr over this many iters
    # cadence
    eval_interval: int = 500
    eval_iters: int = 100
    sample_interval: int = 1000
    log_interval: int = 10
    checkpoint_interval: int = 5000  # also write a named ckpt_<iter>.pt this often
    always_save_checkpoint: bool = False  # if True, save best.pt every eval regardless
    # misc
    seed: int = 1337
    sample_prompt: str = "Once upon a time"
    sample_tokens: int = 200


@dataclass
class Config:
    name: str = "roylm-2"
    data_subdir: str = "tinystories"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # --- derived paths ---------------------------------------------------
    @property
    def data_dir(self):
        return os.path.join(REPO_ROOT, "data", self.data_subdir)

    @property
    def train_txt(self):
        return os.path.join(self.data_dir, "TinyStories-train.txt")

    @property
    def val_txt(self):
        return os.path.join(self.data_dir, "TinyStories-valid.txt")

    @property
    def tokenizer_path(self):
        return os.path.join(self.data_dir, "tokenizer.json")

    @property
    def train_bin(self):
        return os.path.join(self.data_dir, "train.bin")

    @property
    def val_bin(self):
        return os.path.join(self.data_dir, "val.bin")

    @property
    def meta_path(self):
        return os.path.join(self.data_dir, "meta.json")

    @property
    def ckpt_dir(self):
        return os.path.join(REPO_ROOT, "checkpoints", self.name)

    @property
    def best_ckpt(self):
        return os.path.join(self.ckpt_dir, "best.pt")

    @property
    def samples_dir(self):
        return os.path.join(REPO_ROOT, "samples", self.name)

    @property
    def log_csv(self):
        return os.path.join(REPO_ROOT, "logs", f"{self.name}.csv")

    def iter_ckpt(self, it):
        return os.path.join(self.ckpt_dir, f"ckpt_{it:06d}.pt")
