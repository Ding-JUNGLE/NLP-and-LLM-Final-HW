from __future__ import annotations
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class TransformerOutput:
    logits: torch.Tensor  # (B, T, V)

class PositionalEncoding(nn.Module):
    """
    Absolute sinusoidal positional encoding.
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 2048):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)  # (L, D)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (L,1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # even
        pe[:, 1::2] = torch.cos(position * div_term)  # odd
        pe = pe.unsqueeze(0)  # (1, L, D)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

def generate_square_subsequent_mask(sz: int, device: torch.device) -> torch.Tensor:
    # bool mask: True means "masked / not allowed"
    return torch.triu(torch.ones((sz, sz), dtype=torch.bool, device=device), diagonal=1)


class TransformerSeq2Seq(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_len: int = 2048,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.d_model = d_model

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout, max_len=max_len)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,  # IMPORTANT: (B,T,D)
            norm_first=False,  # baseline: Post-LN (LayerNorm in PyTorch layers)
        )

        self.out_proj = nn.Linear(d_model, vocab_size)

    def forward(self, src_ids: torch.Tensor, tgt_inp_ids: torch.Tensor) -> TransformerOutput:
        """
        src_ids: (B,S)
        tgt_inp_ids: (B,T)  (teacher forcing input, usually tgt[:, :-1])
        """
        device = src_ids.device
        B, S = src_ids.size()
        _, T = tgt_inp_ids.size()

        src_key_padding_mask = (src_ids == self.pad_id)  # True means "ignore"
        tgt_key_padding_mask = (tgt_inp_ids == self.pad_id)

        tgt_mask = generate_square_subsequent_mask(T, device=device)  # (T,T)

        src_emb = self.pos_enc(self.tok_emb(src_ids) * math.sqrt(self.d_model))  # (B,S,D)
        tgt_emb = self.pos_enc(self.tok_emb(tgt_inp_ids) * math.sqrt(self.d_model))  # (B,T,D)

        out = self.transformer(
            src=src_emb,
            tgt=tgt_emb,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
            tgt_mask=tgt_mask,
        )  # (B,T,D)

        logits = self.out_proj(out)  # (B,T,V)
        return TransformerOutput(logits=logits)

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 128,
        min_len: int = 1,
    ) -> torch.Tensor:
        """
        src_ids: (B,S)
        returns: (B, L) predicted token ids (without BOS), may include EOS
        """
        device = src_ids.device
        B = src_ids.size(0)

        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=device)  # (B,1)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        outs = []

        for step in range(max_len):
            out = self.forward(src_ids, ys)  # logits (B, t, V)
            next_logits = out.logits[:, -1, :]  # (B,V)

            if step < min_len:
                next_logits[:, eos_id] = -1e9

            next_tok = next_logits.argmax(dim=-1)  # (B,)
            outs.append(next_tok)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)

            finished |= (next_tok == eos_id)
            if finished.all():
                break

        return torch.stack(outs, dim=1)  # (B,L)
