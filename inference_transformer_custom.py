from __future__ import annotations
import argparse
import json
import torch

from src.tokenizer_spm import SpmTokenizer
from src.models.transformer_custom import TransformerCustomSeq2Seq

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spm_model", required=True)
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--output_txt", required=True)
    ap.add_argument("--direction", default="zh2en", choices=["zh2en","en2zh"])
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--min_len", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()

@torch.no_grad()
def main():
    args = parse_args()
    tok = SpmTokenizer(args.spm_model)
    vocab_size = tok.sp.get_piece_size()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    a = ckpt.get("args", {})

    model = TransformerCustomSeq2Seq(
        vocab_size=vocab_size,
        pad_id=tok.pad_id,
        d_model=int(a.get("d_model", 256)),
        nhead=int(a.get("nhead", 4)),
        enc_layers=int(a.get("enc_layers", 4)),
        dec_layers=int(a.get("dec_layers", 4)),
        ffn_dim=int(a.get("ffn_dim", 1024)),
        dropout=float(a.get("dropout", 0.1)),
        max_len=max(2048, int(a.get("max_len", 128)) + 8),
        pos_type=str(a.get("pos", "absolute")),
        norm_type=str(a.get("norm", "layernorm")),
        max_rel=int(a.get("max_rel", 32)),
    )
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

            out_ids = model.greedy_decode(
                src_t, bos_id=tok.bos_id, eos_id=tok.eos_id,
                max_len=args.max_len, min_len=args.min_len
            )[0].tolist()

            pred = tok.decode(out_ids)
            w.write(pred.strip() + "\n")

    print(f"Wrote: {args.output_txt}")

if __name__ == "__main__":
    main()
