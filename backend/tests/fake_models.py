"""Deterministic stand-in for an embedding model: texts that share words are close."""

import re
import zlib

import numpy as np


class BagOfWordsModel:
    max_seq_length = 128

    def encode(self, texts, **kwargs):
        out = np.full((len(texts), 64), 0.01)
        for row, text in zip(out, texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                row[zlib.crc32(word.encode()) % 64] += 1.0
        return out

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [[0, 1, 2] for _ in texts]}