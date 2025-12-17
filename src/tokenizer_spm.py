from __future__ import annotations
import sentencepiece as spm
from typing import List

class SpmTokenizer:
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor()
        ok = self.sp.load(model_path)
        if not ok:
            raise RuntimeError(f"Failed to load SentencePiece model: {model_path}")

        # You fixed these IDs during training
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

    def encode(self, text: str, add_bos_eos: bool = True) -> List[int]:
        ids = self.sp.encode(text.strip(), out_type=int)
        if add_bos_eos:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        # remove special tokens
        cleaned = [i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
        return self.sp.decode(cleaned)
