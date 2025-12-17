from __future__ import annotations
import argparse
import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--output_txt", required=True)
    ap.add_argument("--direction", default="zh2en", choices=["zh2en", "en2zh"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_src_len", type=int, default=128)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--len_penalty", type=float, default=1.0)
    ap.add_argument("--min_len", type=int, default=1)
    return ap.parse_args()

@torch.no_grad()
def main():
    args = parse_args()
    tok = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir)
    device = torch.device(args.device)
    model.to(device).eval()

    if args.direction == "zh2en":
        prefix = "translate Chinese to English: "
        src_key = "zh"
    else:
        prefix = "translate English to Chinese: "
        src_key = "en"

    src_texts = []
    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            src_texts.append(prefix + (obj.get(src_key) or "").strip())

    outs = []
    bs = args.batch_size
    for i in range(0, len(src_texts), bs):
        batch = src_texts[i:i+bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=args.max_src_len).to(device)
        gen = model.generate(
            **enc,
            max_length=args.max_len,
            min_length=args.min_len,
            num_beams=args.num_beams,
            length_penalty=args.len_penalty,
            early_stopping=True,
        )
        dec = tok.batch_decode(gen, skip_special_tokens=True)
        outs.extend([x.strip() for x in dec])

    with open(args.output_txt, "w", encoding="utf-8") as f:
        for line in outs:
            f.write(line + "\n")

    print("Wrote:", args.output_txt)

if __name__ == "__main__":
    main()
