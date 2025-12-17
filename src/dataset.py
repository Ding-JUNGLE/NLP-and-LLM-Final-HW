from __future__ import annotations
import json
from dataclasses import dataclass
from typing import List, Dict, Any
from torch.utils.data import Dataset
from .tokenizer_spm import SpmTokenizer

@dataclass
class Example:
    src_ids: List[int]
    tgt_ids: List[int]

class ZhEnJsonlDataset(Dataset):
    """
    direction=zh2en: src=zh, tgt=en
    """
    def __init__(
        self,
        jsonl_path: str,
        tokenizer: SpmTokenizer,
        direction: str = "zh2en",
        max_len: int = 128,
    ):
        assert direction in ("zh2en", "en2zh")
        self.examples: List[Example] = []
        self.tok = tokenizer

        src_key, tgt_key = ("zh", "en") if direction == "zh2en" else ("en", "zh")

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                obj: Dict[str, Any] = json.loads(line)
                src = (obj.get(src_key) or "").strip()
                tgt = (obj.get(tgt_key) or "").strip()
                if not src or not tgt:
                    continue

                src_ids = self.tok.encode(src, add_bos_eos=True)
                tgt_ids = self.tok.encode(tgt, add_bos_eos=True)

                if len(src_ids) > max_len or len(tgt_ids) > max_len:
                    continue

                self.examples.append(Example(src_ids=src_ids, tgt_ids=tgt_ids))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Example:
        return self.examples[idx]
