import argparse, re
from pathlib import Path
import matplotlib.pyplot as plt

EPOCH_RE = re.compile(r"Epoch\s+(\d+):\s+train_loss=([0-9.]+)\s+valid_loss=([0-9.]+)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    text = Path(args.log).read_text(encoding="utf-8", errors="ignore")
    eps, tr, va = [], [], []
    for m in EPOCH_RE.finditer(text):
        eps.append(int(m.group(1)))
        tr.append(float(m.group(2)))
        va.append(float(m.group(3)))

    if not eps:
        raise SystemExit(f"No epoch loss lines matched in {args.log}")

    plt.figure()
    plt.plot(eps, tr, label="train_loss")
    plt.plot(eps, va, label="valid_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    if args.title:
        plt.title(args.title)
    plt.legend()
    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out)
    print("Wrote:", args.out)

if __name__ == "__main__":
    main()
