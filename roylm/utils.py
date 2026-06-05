"""Small shared helpers: device, seeding, LR schedule, CSV logging, config load."""
import csv
import importlib.util
import math
import os

import torch


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(it, lr, min_lr, warmup_iters, lr_decay_iters):
    """Linear warmup then cosine decay to min_lr (the nanoGPT schedule)."""
    if it < warmup_iters:
        return lr * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / max(1, lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0
    return min_lr + coeff * (lr - min_lr)


def human(n):
    """Human-readable parameter count, e.g. 31_200_000 -> '31.2M'."""
    for unit in ("", "K", "M", "B"):
        if abs(n) < 1000:
            return f"{n:.1f}{unit}" if unit else f"{n}"
        n /= 1000
    return f"{n:.1f}T"


def format_time(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}h{m:02d}m" if h else f"{m:d}m{s:02d}s"


def load_config(path):
    """Import a config file by path and return its `config` object."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"config not found: {path}")
    spec = importlib.util.spec_from_file_location("roylm_user_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "config"):
        raise ValueError(f"{path} must define a top-level `config` variable")
    return module.config


class CSVLogger:
    """Append-only CSV writer. Writes a header on first creation, and appends
    on resume (so a resumed run continues the same log file)."""

    def __init__(self, path, fieldnames):
        self.path = path
        self.fieldnames = list(fieldnames)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(self.fieldnames)

    def log(self, row):
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in self.fieldnames])
