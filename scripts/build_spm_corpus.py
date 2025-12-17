import json
from pathlib import Path
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--out_txt", required=True)
    ap.add_argument("--direction", default="zh2en", choices=["zh2en","en2zh"])
    ap.add_argument("--max_chars", type=int, default=400)  # 初版：按字符长度粗过滤
    args = ap.parse_args()

    src_key, tgt_key = ("zh","en") if args.direction=="zh2en" else ("en","zh")

    inp = Path(args.input_jsonl)
    out = Path(args.out_txt)
    out.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    total = 0
    with inp.open("r", encoding="utf-8") as f, out.open("w", encoding="utf-8") as w:
        for line in f:
            total += 1
            obj = json.loads(line)
            src = obj[src_key].strip()
            tgt = obj[tgt_key].strip()
            if not src or not tgt:
                continue
            if len(src) > args.max_chars or len(tgt) > args.max_chars:
                continue

            # Joint SentencePiece：把 src 和 tgt 都写进去，学共享子词表
            w.write(src.replace("\n", " ") + "\n")
            w.write(tgt.replace("\n", " ") + "\n")
            kept += 1

    print(f"Input: {inp}")
    print(f"Output: {out}")
    print(f"Total lines: {total}, kept pairs: {kept}")

if __name__ == "__main__":
    main()
