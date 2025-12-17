from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

@dataclass
class Seq2SeqOutput:
    logits: torch.Tensor  # (B, T, V)

class Encoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hid_dim: int, num_layers: int, pad_id: int, rnn_type: str = "gru"):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.rnn_type = rnn_type.lower()
        rnn_cls = nn.GRU if self.rnn_type == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=emb_dim,
            hidden_size=hid_dim,
            num_layers=num_layers,
            bidirectional=False,
            batch_first=True,
        )

    def forward(self, src_ids: torch.Tensor, src_lens: torch.Tensor):
        emb = self.emb(src_ids)  # (B,S,E)
        packed = pack_padded_sequence(emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, h = self.rnn(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)  # (B,S,H)
        return out, h

class DotAttention(nn.Module):
    def forward(self, dec_h: torch.Tensor, enc_out: torch.Tensor, enc_mask: torch.Tensor):
        # score = enc_out · dec_h
        scores = torch.bmm(enc_out, dec_h.unsqueeze(2)).squeeze(2)  # (B,S)
        scores = scores.masked_fill(~enc_mask, -1e9)
        attn = F.softmax(scores, dim=1)
        ctx = torch.bmm(attn.unsqueeze(1), enc_out).squeeze(1)  # (B,H)
        return ctx, attn

class GeneralAttention(nn.Module):
    """
    multiplicative / general (Luong): score(h_t, h_s) = h_t^T W h_s
    """
    def __init__(self, hid_dim: int):
        super().__init__()
        self.W = nn.Linear(hid_dim, hid_dim, bias=False)

    def forward(self, dec_h: torch.Tensor, enc_out: torch.Tensor, enc_mask: torch.Tensor):
        dec_proj = self.W(dec_h)  # (B,H)
        scores = torch.bmm(enc_out, dec_proj.unsqueeze(2)).squeeze(2)  # (B,S)
        scores = scores.masked_fill(~enc_mask, -1e9)
        attn = F.softmax(scores, dim=1)
        ctx = torch.bmm(attn.unsqueeze(1), enc_out).squeeze(1)
        return ctx, attn

class AdditiveAttention(nn.Module):
    """
    additive (Bahdanau): score = v^T tanh(W_enc h_s + W_dec h_t)
    """
    def __init__(self, hid_dim: int, attn_dim: int | None = None):
        super().__init__()
        if attn_dim is None:
            attn_dim = hid_dim
        self.W_enc = nn.Linear(hid_dim, attn_dim, bias=False)
        self.W_dec = nn.Linear(hid_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_h: torch.Tensor, enc_out: torch.Tensor, enc_mask: torch.Tensor):
        # enc_out: (B,S,H) -> (B,S,A)
        enc_feat = self.W_enc(enc_out)
        # dec_h: (B,H) -> (B,1,A)
        dec_feat = self.W_dec(dec_h).unsqueeze(1)
        e = self.v(torch.tanh(enc_feat + dec_feat)).squeeze(2)  # (B,S)
        e = e.masked_fill(~enc_mask, -1e9)
        attn = F.softmax(e, dim=1)
        ctx = torch.bmm(attn.unsqueeze(1), enc_out).squeeze(1)
        return ctx, attn

def build_attention(attn_type: str, hid_dim: int) -> nn.Module:
    attn_type = attn_type.lower()
    if attn_type == "dot":
        return DotAttention()
    if attn_type in ("general", "multiplicative"):
        return GeneralAttention(hid_dim)
    if attn_type in ("additive", "bahdanau"):
        return AdditiveAttention(hid_dim)
    raise ValueError(f"Unknown attn_type: {attn_type}")

class Decoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hid_dim: int, num_layers: int, pad_id: int,
                 rnn_type: str = "gru", attn_type: str = "dot"):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.rnn_type = rnn_type.lower()
        rnn_cls = nn.GRU if self.rnn_type == "gru" else nn.LSTM

        self.attn = build_attention(attn_type, hid_dim)

        self.rnn = rnn_cls(
            input_size=emb_dim + hid_dim,
            hidden_size=hid_dim,
            num_layers=num_layers,
            bidirectional=False,
            batch_first=True,
        )
        self.fc_out = nn.Linear(hid_dim + hid_dim, vocab_size)

    def forward_step(self, y_t: torch.Tensor, h, enc_out: torch.Tensor, enc_mask: torch.Tensor):
        emb = self.emb(y_t).unsqueeze(1)  # (B,1,E)

        if isinstance(h, tuple):   # LSTM
            h_top = h[0][-1]       # (B,H)
        else:                      # GRU
            h_top = h[-1]          # (B,H)

        ctx, attn = self.attn(h_top, enc_out, enc_mask)  # (B,H)

        rnn_in = torch.cat([emb, ctx.unsqueeze(1)], dim=2)  # (B,1,E+H)
        out, h_new = self.rnn(rnn_in, h)  # out: (B,1,H)
        out = out.squeeze(1)

        logits = self.fc_out(torch.cat([out, ctx], dim=1))  # (B,V)
        return logits, h_new, attn

class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, pad_id: int):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pad_id = pad_id

    def forward(self, src_ids: torch.Tensor, src_lens: torch.Tensor, tgt_ids: torch.Tensor, teacher_forcing_ratio: float = 1.0) -> Seq2SeqOutput:
        device = src_ids.device
        B, T = tgt_ids.size()
        V = self.decoder.fc_out.out_features

        enc_out, enc_h = self.encoder(src_ids, src_lens)
        S = enc_out.size(1)
        enc_mask = (torch.arange(S, device=device).unsqueeze(0) < src_lens.unsqueeze(1))  # (B,S)

        dec_h = enc_h
        logits_all = torch.zeros(B, T - 1, V, device=device)

        y_t = tgt_ids[:, 0]  # BOS
        for t in range(T - 1):
            logits, dec_h, _ = self.decoder.forward_step(y_t, dec_h, enc_out, enc_mask)
            logits_all[:, t, :] = logits
            use_tf = (torch.rand(1, device=device).item() < teacher_forcing_ratio)
            y_t = tgt_ids[:, t + 1] if use_tf else logits.argmax(dim=-1)

        return Seq2SeqOutput(logits=logits_all)

    @torch.no_grad()
    def greedy_decode(self, src_ids: torch.Tensor, src_lens: torch.Tensor, bos_id: int, eos_id: int, max_len: int = 128):
        device = src_ids.device
        enc_out, enc_h = self.encoder(src_ids, src_lens)
        S = enc_out.size(1)
        enc_mask = (torch.arange(S, device=device).unsqueeze(0) < src_lens.unsqueeze(1))

        dec_h = enc_h
        B = src_ids.size(0)
        y_t = torch.full((B,), bos_id, dtype=torch.long, device=device)

        outputs = []
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len):
            logits, dec_h, _ = self.decoder.forward_step(y_t, dec_h, enc_out, enc_mask)
            y_t = logits.argmax(dim=-1)
            outputs.append(y_t)
            finished |= (y_t == eos_id)
            if finished.all():
                break

        return torch.stack(outputs, dim=1)  # (B,L)
