import argparse
import os
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple

BLEU_RE = re.compile(
    r"BLEU\s*=\s*([0-9.]+).*?\(BP\s*=\s*([0-9.]+)\s+ratio\s*=\s*([0-9.]+)\s+hyp_len\s*=\s*(\d+)\s+ref_len\s*=\s*(\d+)\)",
    re.IGNORECASE
)

EPOCH_RE = re.compile(r"Epoch\s+(\d+):\s+train_loss=([0-9.]+)\s+valid_loss=([0-9.]+)")
TIME_RE = re.compile(r"Elapsed \(wall clock\) time.*?:\s*([0-9:.\-]+)")
RSS_RE  = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")

def latex_escape(s: str) -> str:
    # Minimal escaping for table cells
    return (s.replace("\\", "\\textbackslash{}")
             .replace("_", "\\_")
             .replace("%", "\\%")
             .replace("&", "\\&")
             .replace("#", "\\#")
             .replace("$", "\\$")
             .replace("{", "\\{")
             .replace("}", "\\}")
             .replace("~", "\\textasciitilde{}")
             .replace("^", "\\textasciicircum{}"))

def parse_bleu_text(text: str):
    m = BLEU_RE.search(text)
    if not m:
        return None
    bleu, bp, ratio, hyp, ref = m.groups()
    return {
        "bleu": float(bleu),
        "bp": float(bp),
        "ratio": float(ratio),
        "hyp_len": int(hyp),
        "ref_len": int(ref),
    }

def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")

def parse_time_and_rss(log_text: str):
    t = TIME_RE.search(log_text)
    r = RSS_RE.search(log_text)
    out = {}
    if t:
        out["wall"] = t.group(1)
    if r:
        out["max_rss_kb"] = int(r.group(1))
    return out

def parse_epochs(log_text: str) -> List[Tuple[int, float, float]]:
    rows = []
    for m in EPOCH_RE.finditer(log_text):
        ep = int(m.group(1))
        tr = float(m.group(2))
        va = float(m.group(3))
        rows.append((ep, tr, va))
    return rows

def family_from_name(name: str) -> str:
    n = name.lower()
    if n.startswith("rnn_"):
        return "RNN"
    if n.startswith("tr_") or n.startswith("transformer_") or n.startswith("tc_"):
        return "Transformer"
    if n.startswith("t5_"):
        return "T5"
    if n.startswith("mt5_"):
        return "mT5"
    return "Other"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="report/results")
    ap.add_argument("--out", default="tables_auto.tex")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    assert results_dir.exists(), f"Missing results_dir: {results_dir}"

    # 1) Parse per-experiment BLEU files in report/results
    exp_metrics: Dict[str, Dict[str, Any]] = {}
    for p in sorted(results_dir.glob("*_bleu.txt")):
        txt = read_text(p)
        met = parse_bleu_text(txt)
        if not met:
            continue
        exp = p.name.replace("_bleu.txt", "")
        met["exp"] = exp
        met["family"] = family_from_name(exp)
        # Attach time & rss if a matching .log exists
        logp = results_dir / f"{exp}.log"
        if logp.exists():
            logtxt = read_text(logp)
            met.update(parse_time_and_rss(logtxt))
            met["epochs"] = parse_epochs(logtxt)
        exp_metrics[exp] = met

    # 2) Parse global outputs BLEU tsv (for ablation tables)
    tsv = results_dir / "bleu_all_outputs.tsv"
    tsv_rows = []
    if tsv.exists():
        for line in read_text(tsv).splitlines():
            if not line.strip() or line.startswith("file\t"):
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            fname, bl = parts
            met = parse_bleu_text(bl)
            if not met:
                continue
            met["file"] = fname
            met["bleu_line"] = bl
            tsv_rows.append(met)

    # Best per family from exp_metrics (more “official” because includes signature files)
    best_by_family = {}
    for exp, met in exp_metrics.items():
        fam = met["family"]
        if fam not in best_by_family or met["bleu"] > best_by_family[fam]["bleu"]:
            best_by_family[fam] = met

    # Helper: get TSV metrics by exact filename
    def tsv_by_file(fn: str):
        for r in tsv_rows:
            if r.get("file") == fn:
                return r
        return None

    # Build Transformer ablation table using TSV if present (these exist in your earlier sweep)
    transformer_ablation_files = [
        "transformer_abs_ln_greedy_test.txt",
        "transformer_abs_ln_fixlr_greedy_test.txt",
        "tc_abs_ln_greedy_test.txt",
        "tc_abs_rms_greedy_test.txt",
        "tc_rel_ln_greedy_test.txt",
        "tc_rel_rms_greedy_test.txt",
    ]

    # Build T5 decode ablation (v2) using TSV
    t5_decode = {}  # (lp, min) -> bleu/ratio
    for r in tsv_rows:
        f = r.get("file", "")
        m = re.match(r"t5_small_v2_beam4_lp([0-9.]+)_min(\d+)\.txt$", f)
        if m:
            lp = float(m.group(1))
            mn = int(m.group(2))
            t5_decode[(lp, mn)] = (r["bleu"], r["ratio"])

    lps = sorted({k[0] for k in t5_decode.keys()})
    mins = sorted({k[1] for k in t5_decode.keys()})

    # RNN key table from exp_metrics
    rnn_rows = []
    for exp, met in exp_metrics.items():
        if met["family"] == "RNN":
            rnn_rows.append(met)
    rnn_rows.sort(key=lambda x: (-x["bleu"], x["exp"]))

    # Transformer trained-now table from exp_metrics (base/custom)
    tr_rows = []
    for exp, met in exp_metrics.items():
        if met["family"] == "Transformer":
            tr_rows.append(met)
    tr_rows.sort(key=lambda x: (-x["bleu"], x["exp"]))

    # Write LaTeX
    out = []
    out.append("% Auto-generated tables from report/results. Do not edit by hand.\n")

    # Best-by-family table (include both exp-id and metrics)
    out.append("\\begin{table}[H]\n\\centering\n")
    out.append("\\caption{Best runs by model family (from report/results/*\\_bleu.txt).}\n")
    out.append("\\label{tab:best_auto}\n")
    out.append("\\begin{tabular}{l l r r r l l}\n\\toprule\n")
    out.append("Family & Exp ID & BLEU & BP & Ratio & hyp/ref & Time (wall) \\\\\n\\midrule\n")
    for fam in ["T5", "RNN", "Transformer", "mT5", "Other"]:
        if fam in best_by_family:
            m = best_by_family[fam]
            wall = m.get("wall", "--")
            out.append(
                f"{fam} & {latex_escape(m['exp'])} & {m['bleu']:.2f} & {m['bp']:.3f} & {m['ratio']:.3f} & "
                f"{m['hyp_len']}/{m['ref_len']} & {latex_escape(str(wall))} \\\\\n"
            )
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

    # RNN table (top few rows)
    out.append("\\begin{table}[H]\n\\centering\n")
    out.append("\\caption{RNN runs (sorted by BLEU). Max RSS is CPU RAM from /usr/bin/time -v.}\n")
    out.append("\\label{tab:rnn_auto}\n")
    out.append("\\begin{tabular}{l r r r l l r}\n\\toprule\n")
    out.append("Exp ID & BLEU & BP & Ratio & hyp/ref & Time & MaxRSS(MB) \\\\\n\\midrule\n")
    for m in rnn_rows[:12]:
        wall = m.get("wall", "--")
        rss_mb = (m.get("max_rss_kb", 0) / 1024.0) if "max_rss_kb" in m else 0.0
        rss_cell = f"{rss_mb:.0f}" if rss_mb > 0 else "--"
        out.append(
            f"{latex_escape(m['exp'])} & {m['bleu']:.2f} & {m['bp']:.3f} & {m['ratio']:.3f} & "
            f"{m['hyp_len']}/{m['ref_len']} & {latex_escape(str(wall))} & {rss_cell} \\\\\n"
        )
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

    # Transformer table (trained-now)
    out.append("\\begin{table}[H]\n\\centering\n")
    out.append("\\caption{Transformer runs found in report/results/*\\_bleu.txt (sorted by BLEU).}\n")
    out.append("\\label{tab:tr_auto}\n")
    out.append("\\begin{tabular}{l r r r l l}\n\\toprule\n")
    out.append("Exp ID & BLEU & BP & Ratio & hyp/ref & Time \\\\\n\\midrule\n")
    for m in tr_rows[:12]:
        wall = m.get("wall", "--")
        out.append(
            f"{latex_escape(m['exp'])} & {m['bleu']:.2f} & {m['bp']:.3f} & {m['ratio']:.3f} & "
            f"{m['hyp_len']}/{m['ref_len']} & {latex_escape(str(wall))} \\\\\n"
        )
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

    # Transformer ablation table from TSV (if available)
    if tsv_rows:
        out.append("\\begin{table}[H]\n\\centering\n")
        out.append("\\caption{Transformer ablations (from bleu\\_all\\_outputs.tsv).}\n")
        out.append("\\label{tab:tr_ablation_tsv}\n")
        out.append("\\begin{tabular}{l r r r l}\n\\toprule\n")
        out.append("Output file & BLEU & BP & Ratio & hyp/ref \\\\\n\\midrule\n")
        for fn in transformer_ablation_files:
            r = tsv_by_file(fn)
            if not r:
                continue
            out.append(
                f"{latex_escape(fn)} & {r['bleu']:.2f} & {r['bp']:.3f} & {r['ratio']:.3f} & {r['hyp_len']}/{r['ref_len']} \\\\\n"
            )
        out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

    # T5 decoding ablation pivot (v2) from TSV
    if t5_decode and lps and mins:
        out.append("\\begin{table}[H]\n\\centering\n")
        out.append("\\caption{T5 decoding ablation for v2 (beam=4): BLEU (ratio), from bleu\\_all\\_outputs.tsv.}\n")
        out.append("\\label{tab:t5_decode_auto}\n")
        cols = "c " * (len(mins) + 1)
        out.append(f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n")
        header = "len\\_penalty & " + " & ".join([f"min={m}" for m in mins]) + " \\\\\n\\midrule\n"
        out.append(header)
        for lp in lps:
            row = [f"{lp:.1f}"]
            for mn in mins:
                if (lp, mn) in t5_decode:
                    b, rt = t5_decode[(lp, mn)]
                    row.append(f"{b:.2f} ({rt:.3f})")
                else:
                    row.append("--")
            out.append(" & ".join(row) + " \\\\\n")
        out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

    Path(args.out).write_text("".join(out), encoding="utf-8")
    print(f"Wrote {args.out} (tables)")

if __name__ == "__main__":
    main()
