"""RoyLM-2: a small-but-real pretrained decoder-only Transformer.

Where RoyLM-0 taught GPT internals and RoyLM-1 taught tokenization, RoyLM-2 is
about the *engineering pipeline* around pretraining: a config system, learning-
rate scheduling, gradient accumulation, checkpointing + resume, CSV experiment
logs, evaluation, and visualization.
"""
