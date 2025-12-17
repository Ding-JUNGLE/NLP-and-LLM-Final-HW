from __future__ import annotations
from typing import List, Tuple
import torch
from .dataset import Example
from .tokenizer_spm import SpmTokenizer

def pad_1d(seqs: List[List[int]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    lens = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    max_len = int(lens.max().item()) if len(seqs) > 0 else 0
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out, lens

def make_collate_fn(tokenizer: SpmTokenizer):
    pad_id = tokenizer.pad_id

    def collate(batch: List[Example]):
        src = [ex.src_ids for ex in batch]
        tgt = [ex.tgt_ids for ex in batch]
        src_ids, src_lens = pad_1d(src, pad_id)
        tgt_ids, tgt_lens = pad_1d(tgt, pad_id)
        return {
            "src_ids": src_ids,
            "src_lens": src_lens,
            "tgt_ids": tgt_ids,
            "tgt_lens": tgt_lens,
        }

    return collate
