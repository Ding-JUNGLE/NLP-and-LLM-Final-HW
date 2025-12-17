import argparse, re
from pathlib import Path

BLEU_RE = re.compile(
    r"BLEU\s*=\s*([0-9.]+).*?\(BP\s*=\s*([0-9.]+)\s+ratio\s*=\s*([0-9.]+)\s+hyp_len\s*=\s*(\d+)\s+ref_len\s*=\s*(\d+)\)",
    re.IGNORECASE
)

def parse_line(s):
    m = BLEU_RE.search(s)
    if not m: return None
    bleu, bp, ratio, hyp, ref = m.groups()
    return float(bleu), float(bp), float(ratio), int(hyp), int(ref)

def esc(s: str) -> str:
    return (s.replace("\\", "\\textbackslash{}").replace("_", "\\_")
              .replace("%","\\%").replace("&","\\&").replace("#","\\#")
              .replace("$","\\$").replace("{","\\{").replace("}","\\}")
              .replace("~","\\textasciitilde{}").replace("^","\\textasciicircum{}"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default="report/results/bleu_all_outputs.tsv")
    ap.add_argument("--out", default="tables_sensitivity.tex")
    ap.add_argument("--max_rows", type=int, default=30)
    args = ap.parse_args()

    p = Path(args.tsv)
    if not p.exists():
        raise SystemExit(f"Missing TSV: {p}")

    rows = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip() or line.startswith("file\t"):
            continue
        fn, rest = line.split("\t", 1)
        if not fn.startswith("sens_"):
            continue
        met = parse_line(rest)
        if not met:
            continue
        bleu, bp, ratio, hyp, ref = met
        rows.append((fn, bleu, bp, ratio, hyp, ref))

    rows.sort(key=lambda x: (-x[1], x[0]))
    rows = rows[:args.max_rows]

    out = []
    out.append("% Auto-generated from bleu_all_outputs.tsv (sens_* rows)\n")
    out.append("\\begin{table}[H]\n\\centering\n")
    out.append("\\caption{Hyperparameter sensitivity runs (sens\\_*): BLEU and length statistics.}\n")
    out.append("\\label{tab:sensitivity}\n")
    out.append("\\begin{tabular}{l r r r l}\n\\toprule\n")
    out.append("Setting (output file) & BLEU & BP & Ratio & hyp/ref \\\\\n\\midrule\n")
    for fn, bleu, bp, ratio, hyp, ref in rows:
        out.append(f"{esc(fn)} & {bleu:.2f} & {bp:.3f} & {ratio:.3f} & {hyp}/{ref} \\\\\n")
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    Path(args.out).write_text("".join(out), encoding="utf-8")
    print("Wrote:", args.out)
    print("Rows:", len(rows))

if __name__ == "__main__":
    main()
