"""Checkpoint save/load for RoyLM-2, including resume support.

A checkpoint bundles everything needed to either *resume training* (model +
optimizer + bookkeeping) or *run inference* (model + the config needed to
rebuild it + where the tokenizer lives).
"""
import os
from dataclasses import asdict

import torch

from .config import ModelConfig
from .model import GPT


def save(path, model, optimizer, config, iter_num, best_val_loss):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": asdict(config.model),       # plain dict -> rebuildable
        "iter_num": iter_num,
        "best_val_loss": best_val_loss,
        "run_name": config.name,
        "tokenizer_path": os.path.relpath(config.tokenizer_path, start=os.path.dirname(os.path.abspath(path))),
    }, path)


def load(path, device, with_optimizer=False):
    """Load a checkpoint.

    with_optimizer=False -> inference: weights_only=True (loads only tensors and
    plain data, no arbitrary unpickling).

    with_optimizer=True -> resume: needs the optimizer state, which weights_only
    cannot reconstruct, so we use weights_only=False. This is safe here because
    the checkpoint is one we produced ourselves -- never load a resume
    checkpoint from an untrusted source.
    """
    return torch.load(path, map_location=device, weights_only=not with_optimizer)


def build_model(ckpt, device):
    """Rebuild the GPT described by a loaded checkpoint and load its weights."""
    model = GPT(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    model.to(device)
    return model


def resolve_tokenizer_path(ckpt, ckpt_path, fallback):
    """tokenizer_path is stored relative to the checkpoint; resolve it, with a
    fallback to the config default if the field is missing."""
    rel = ckpt.get("tokenizer_path")
    if rel is None:
        return fallback
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), rel))
