"""Byte-level BPE tokenizer for RoyLM-2 (a larger 8,192-token vocabulary).

Same byte-level BPE approach as RoyLM-1 -- the base alphabet is the 256 bytes,
so any text encodes without an <unk> token and the round trip is lossless. The
bigger vocabulary packs more text per token, which matters more here because the
context window doubled to 512.
"""
from __future__ import annotations

import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .config import EOT_TOKEN


class BPETokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self._tok = tokenizer
        eot = tokenizer.token_to_id(EOT_TOKEN)
        self.eot_id = eot if eot is not None else 0

    @classmethod
    def train(cls, files, vocab_size, save_path=None, eot_token=EOT_TOKEN):
        if isinstance(files, str):
            files = [files]
        tok = Tokenizer(models.BPE(unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=[eot_token],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        tok.train(files, trainer)
        wrapper = cls(tok)
        if save_path is not None:
            wrapper.save(save_path)
        return wrapper

    @classmethod
    def load(cls, path):
        return cls(Tokenizer.from_file(path))

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._tok.save(path)

    def encode(self, text: str):
        return self._tok.encode(text).ids

    def decode(self, ids):
        return self._tok.decode(list(ids))

    def id_to_token(self, i):
        """Raw token string for an id, with the byte-level space marker (Ġ)
        shown as a normal space. Handy for plots and inspection."""
        t = self._tok.id_to_token(i)
        return t.replace("Ġ", " ") if t else t

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()
