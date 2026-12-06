"""Drop rows whose task shares any 8-word sequence with a Marco-Bench-MIF English prompt (test leakage).

  .venv-tools/bin/python pipeline/decontam.py data/pipeline/all_verified.jsonl data/pipeline/all_verified_clean.jsonl
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N = 8


def grams(text):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    test = set()
    for line in open(ROOT / "data" / "marco" / "en.jsonl"):
        test |= grams(json.loads(line)["prompt"])
    kept, dropped = [], []
    for r in map(json.loads, open(src)):
        (dropped if grams(r["task"]) & test else kept).append(r)
    with open(dst, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)}, dropped {len(dropped)} for 8-gram overlap with Marco en")
    for r in dropped:
        print("  dropped:", r["task"][:120])


if __name__ == "__main__":
    main()
