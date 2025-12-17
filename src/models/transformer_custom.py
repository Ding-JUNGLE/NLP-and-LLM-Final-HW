from __future__ import annotations
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class TransformerOutput:
    logits: torch.Tensor  # (B,T,V)

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., D)
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight

def build_norm(norm_type: str, dim: int):
    norm_type = norm_type.lower()
    if norm_type in ("layernorm", "ln"):
        return nn.LayerNorm(dim)
    if norm_type in ("rmsnorm", "rms"):
        return RMSNorm(dim)
    raise ValueError(f"Unknown norm_type: {norm_type}")

class PositionalEncoding(nn.Module):
    # absolute sinusoidal
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 2048):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1,L,D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

def causal_mask(T: int, device: torch.device) -> torch.Tensor:
    # bool mask: True means masked
    return torch.triu(torch.ones((T, T), dtype=torch.bool, device=device), diagonal=1)

class RelativePositionBias(nn.Module):
    """
    Simple clipped relative position bias:
      bias[h, i, j] = Emb[clip(j - i, -max_rel, max_rel)][h]
    """
    def __init__(self, nhead: int, max_rel: int = 32):
        super().__init__()
        self.nhead = nhead
        self.max_rel = max_rel
        self.emb = nn.Embedding(2 * max_rel + 1, nhead)

    def forward(self, qlen: int, klen: int, device: torch.device) -> torch.Tensor:
        q_pos = torch.arange(qlen, device=device)[:, None]
        k_pos = torch.arange(klen, device=device)[None, :]
        rel = (k_pos - q_pos).clamp(-self.max_rel, self.max_rel) + self.max_rel  # (qlen,klen)
        b = self.emb(rel)  # (qlen,klen,h)
        return b.permute(2, 0, 1).contiguous()  # (h, qlen, klen)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.dk = d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x_q: torch.Tensor,   # (B, Q, D)
        x_kv: torch.Tensor,  # (B, K, D)
        attn_mask: torch.Tensor | None,         # (Q,K) bool, True means masked
        key_padding_mask: torch.Tensor | None,  # (B,K) bool, True means pad
        rel_pos_bias: torch.Tensor | None,      # (H,Q,K)
    ) -> torch.Tensor:
        B, Q, _ = x_q.size()
        B2, K, _ = x_kv.size()
        assert B == B2

        # project
        q = self.qkv(x_q)[:, :, :self.d_model]
        kv = self.qkv(x_kv)[:, :, self.d_model:]
        k = kv[:, :, :self.d_model]
        v = kv[:, :, self.d_model:]

        # reshape heads
        def split_heads(t):
            return t.view(B, -1, self.nhead, self.dk).transpose(1, 2)  # (B,H,T,dk)

        qh = split_heads(q)  # (B,H,Q,dk)
        kh = split_heads(k)  # (B,H,K,dk)
        vh = split_heads(v)  # (B,H,K,dk)

        # scores
        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(self.dk)  # (B,H,Q,K)

        if rel_pos_bias is not None:
            scores = scores + rel_pos_bias.unsqueeze(0)  # (B,H,Q,K)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), -1e9)

        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(1), -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)

        out = torch.matmul(attn, vh)  # (B,H,Q,dk)
        out = out.transpose(1, 2).contiguous().view(B, Q, self.d_model)
        return self.out(out)

class FeedForward(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)

class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, ffn_dim: int, dropout: float, norm_type: str):
        super().__init__()
        self.norm1 = build_norm(norm_type, d_model)
        self.norm2 = build_norm(norm_type, d_model)
        self.attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = FeedForward(d_model, ffn_dim, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_kpm: torch.Tensor | None, rel_bias: torch.Tensor | None):
        # Pre-Norm
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, h, attn_mask=None, key_padding_mask=src_kpm, rel_pos_bias=rel_bias))
        h = self.norm2(x)
        x = x + self.drop(self.ffn(h))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, ffn_dim: int, dropout: float, norm_type: str):
        super().__init__()
        self.norm1 = build_norm(norm_type, d_model)
        self.norm2 = build_norm(norm_type, d_model)
        self.norm3 = build_norm(norm_type, d_model)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = FeedForward(d_model, ffn_dim, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None,
        tgt_kpm: torch.Tensor | None,
        mem_kpm: torch.Tensor | None,
        rel_bias_self: torch.Tensor | None,
        rel_bias_cross: torch.Tensor | None,
    ):
        h = self.norm1(x)
        x = x + self.drop(self.self_attn(h, h, attn_mask=tgt_mask, key_padding_mask=tgt_kpm, rel_pos_bias=rel_bias_self))

        h = self.norm2(x)
        x = x + self.drop(self.cross_attn(h, memory, attn_mask=None, key_padding_mask=mem_kpm, rel_pos_bias=rel_bias_cross))

        h = self.norm3(x)
        x = x + self.drop(self.ffn(h))
        return x

class TransformerCustomSeq2Seq(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 256,
        nhead: int = 4,
        enc_layers: int = 4,
        dec_layers: int = 4,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        max_len: int = 2048,
        pos_type: str = "absolute",   # "absolute" | "relative"
        norm_type: str = "layernorm", # "layernorm" | "rmsnorm"
        max_rel: int = 32,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.d_model = d_model
        self.pos_type = pos_type.lower()
        self.norm_type = norm_type.lower()

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc = PositionalEncoding(d_model, dropout, max_len=max_len) if self.pos_type == "absolute" else None

        self.rel_enc = RelativePositionBias(nhead, max_rel=max_rel) if self.pos_type == "relative" else None
        self.rel_dec_self = RelativePositionBias(nhead, max_rel=max_rel) if self.pos_type == "relative" else None
        self.rel_dec_cross = RelativePositionBias(nhead, max_rel=max_rel) if self.pos_type == "relative" else None

        self.enc = nn.ModuleList([
            EncoderLayer(d_model, nhead, ffn_dim, dropout, norm_type) for _ in range(enc_layers)
        ])
        self.dec = nn.ModuleList([
            DecoderLayer(d_model, nhead, ffn_dim, dropout, norm_type) for _ in range(dec_layers)
        ])

        self.final_norm = build_norm(norm_type, d_model)
        self.out_proj = nn.Linear(d_model, vocab_size)

        self.drop = nn.Dropout(dropout)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids) * math.sqrt(self.d_model)
        if self.pos_enc is not None:
            x = self.pos_enc(x)
        else:
            x = self.drop(x)
        return x

    def forward(self, src_ids: torch.Tensor, tgt_inp_ids: torch.Tensor) -> TransformerOutput:
        device = src_ids.device
        B, S = src_ids.size()
        _, T = tgt_inp_ids.size()

        src_kpm = (src_ids == self.pad_id)  # (B,S)
        tgt_kpm = (tgt_inp_ids == self.pad_id)  # (B,T)
        tgt_mask = causal_mask(T, device=device)  # (T,T) bool

        src = self.embed(src_ids)        # (B,S,D)
        tgt = self.embed(tgt_inp_ids)    # (B,T,D)

        rel_enc = self.rel_enc(S, S, device) if self.rel_enc is not None else None

        mem = src
        for layer in self.enc:
            mem = layer(mem, src_kpm, rel_enc)

        rel_self = self.rel_dec_self(T, T, device) if self.rel_dec_self is not None else None
        rel_cross = self.rel_dec_cross(T, S, device) if self.rel_dec_cross is not None else None

        x = tgt
        for layer in self.dec:
            x = layer(x, mem, tgt_mask, tgt_kpm, src_kpm, rel_self, rel_cross)

        x = self.final_norm(x)
        logits = self.out_proj(x)  # (B,T,V)
        return TransformerOutput(logits=logits)

    @torch.no_grad()
    def greedy_decode(self, src_ids: torch.Tensor, bos_id: int, eos_id: int, max_len: int = 128, min_len: int = 1):
        device = src_ids.device
        B = src_ids.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        outs = []

        for step in range(max_len):
            out = self.forward(src_ids, ys)
            next_logits = out.logits[:, -1, :]

            if step < min_len:
                next_logits[:, eos_id] = -1e9

            next_tok = next_logits.argmax(dim=-1)
            outs.append(next_tok)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished |= (next_tok == eos_id)
            if finished.all():
                break

        return torch.stack(outs, dim=1)
