from __future__ import annotations
import argparse
import json
import math
import torch
import torch.nn.functional as F

from src.tokenizer_spm import SpmTokenizer
from src.models.rnn_seq2seq import Encoder, Decoder, Seq2Seq

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spm_model", required=True)
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--output_txt", required=True)
    ap.add_argument("--direction", default="zh2en", choices=["zh2en","en2zh"])
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--decode", default="greedy", choices=["greedy", "beam"])
    ap.add_argument("--beam_size", type=int, default=5)
    ap.add_argument("--len_penalty", type=float, default=0.6)  # GNMT style alpha
    ap.add_argument("--min_len", type=int, default=5)          # forbid early EOS

    return ap.parse_args()

def length_penalty(length: int, alpha: float) -> float:
    # GNMT length penalty: ((5+L)/6)^alpha
    if alpha <= 0:
        return 1.0
    return ((5.0 + float(length)) / 6.0) ** alpha

@torch.no_grad()
def beam_decode_one(model: Seq2Seq, src_ids_1: torch.Tensor, src_len_1: torch.Tensor,
                    bos_id: int, eos_id: int, max_len: int,
                    beam_size: int, alpha: float, min_len: int):
    """
    src_ids_1: (1,S), src_len_1: (1,)
    return: List[int] (token ids, without BOS, may include EOS)
    """
    device = src_ids_1.device
    enc_out, enc_h = model.encoder(src_ids_1, src_len_1)
    S = enc_out.size(1)
    enc_mask = (torch.arange(S, device=device).unsqueeze(0) < src_len_1.unsqueeze(1))

    # beam elements: (logp, seq, h, y_t, finished)
    beams = [(0.0, [], enc_h, bos_id, False)]

    for step in range(max_len):
        candidates = []
        for logp, seq, h, y_t, finished in beams:
            if finished:
                candidates.append((logp, seq, h, y_t, True))
                continue

            y = torch.tensor([y_t], dtype=torch.long, device=device)
            logits, h_new, _ = model.decoder.forward_step(y, h, enc_out, enc_mask)  # logits (1,V)
            log_probs = F.log_softmax(logits.squeeze(0), dim=-1)  # (V,)

            if step < min_len:
                log_probs[eos_id] = -1e9

            topk_logp, topk_ids = torch.topk(log_probs, k=beam_size)
            for lp, tid in zip(topk_logp.tolist(), topk_ids.tolist()):
                new_seq = seq + [tid]
                new_logp = logp + lp
                new_finished = (tid == eos_id)
                candidates.append((new_logp, new_seq, h_new, tid, new_finished))

        # rank by normalized score
        def score(item):
            logp, seq, *_ = item
            lp = length_penalty(len(seq), alpha)
            return logp / lp

        candidates.sort(key=score, reverse=True)
        beams = candidates[:beam_size]

        if all(b[-1] for b in beams):
            break

    # choose best finished if any, else best overall
    finished = [b for b in beams if b[-1]]
    best = finished[0] if finished else beams[0]
    return best[1]

@torch.no_grad()
def main():
    args = parse_args()
    tok = SpmTokenizer(args.spm_model)
    vocab_size = tok.sp.get_piece_size()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    train_args = ckpt.get("args", {})

    rnn_type = train_args.get("rnn_type", "gru")
    attn_type = train_args.get("attn", "dot")
    emb_dim  = int(train_args.get("emb_dim", 256))
    hid_dim  = int(train_args.get("hid_dim", 512))
    num_layers = int(train_args.get("num_layers", 2))

    enc = Encoder(vocab_size, emb_dim, hid_dim, num_layers, tok.pad_id, rnn_type=rnn_type)
    dec = Decoder(vocab_size, emb_dim, hid_dim, num_layers, tok.pad_id, rnn_type=rnn_type, attn_type=attn_type)
    model = Seq2Seq(enc, dec, pad_id=tok.pad_id)
    model.load_state_dict(ckpt["model_state"])
    model.to(args.device)
    model.eval()

    src_key = "zh" if args.direction == "zh2en" else "en"

    with open(args.input_jsonl, "r", encoding="utf-8") as f, open(args.output_txt, "w", encoding="utf-8") as w:
        for line in f:
            obj = json.loads(line)
            src = (obj.get(src_key) or "").strip()
            if not src:
                w.write("\n")
                continue

            src_ids = tok.encode(src, add_bos_eos=True)
            src_t = torch.tensor([src_ids], dtype=torch.long, device=args.device)
            src_l = torch.tensor([len(src_ids)], dtype=torch.long, device=args.device)

            if args.decode == "greedy":
                out_ids = model.greedy_decode(src_t, src_l, tok.bos_id, tok.eos_id, max_len=args.max_len)[0].tolist()
            else:
                out_ids = beam_decode_one(
                    model, src_t, src_l, tok.bos_id, tok.eos_id,
                    max_len=args.max_len, beam_size=args.beam_size,
                    alpha=args.len_penalty, min_len=args.min_len
                )

            pred = tok.decode(out_ids)
            w.write(pred.strip() + "\n")

    print(f"Wrote: {args.output_txt}")

if __name__ == "__main__":
    main()
