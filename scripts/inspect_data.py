import json
import glob

def inspect(path, n=2):
    print("\nFile:", path)
    cnt = 0
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            if i < n:
                print(f"[sample {i}] keys =", list(obj.keys()))
                print(f"[sample {i}] obj  =", obj)
            cnt += 1
    print("lines:", cnt)

if __name__ == "__main__":
    files = sorted(glob.glob("mt_zh_en/data/raw/**/*.jsonl", recursive=True))
    print("Found:", files)
    for fp in files:
        inspect(fp)
