from __future__ import annotations
import argparse
import json
from sacrebleu.metrics import BLEU

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_jsonl", required=True)
    ap.add_argument("--pred_txt", required=True)
    ap.add_argument("--direction", default="zh2en", choices=["zh2en","en2zh"])
    return ap.parse_args()

def main():
    args = parse_args()
    ref_key = "en" if args.direction == "zh2en" else "zh"

    refs = []
    with open(args.ref_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            refs.append((obj.get(ref_key) or "").strip())

    hyps = []
    with open(args.pred_txt, "r", encoding="utf-8") as f:
        for line in f:
            hyps.append(line.strip())

    assert len(refs) == len(hyps), f"ref={len(refs)} hyp={len(hyps)} mismatch"

    bleu = BLEU()
    score = bleu.corpus_score(hyps, [refs])
    print(score.format())

    # compatible signature printing across sacrebleu versions
    sig = None
    if hasattr(score, "signature"):
        sig = getattr(score, "signature")
    elif hasattr(bleu, "get_signature"):
        sig = bleu.get_signature()
    elif hasattr(bleu, "signature"):
        sig = bleu.signature

    if sig is not None:
        print("signature:", sig)

if __name__ == "__main__":
    main()
