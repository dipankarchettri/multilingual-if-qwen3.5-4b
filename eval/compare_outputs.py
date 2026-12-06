"""Sanity check a tuned run against base on the same prompts: identical-response share, length, empties,
leftover think tags, finish reasons. An adapter that was silently not applied shows ~100% identical.

  .venv-tools/bin/python eval/compare_outputs.py results/qwen35-4b-base-g035 results/check-localize
"""
import json
import sys
from pathlib import Path


def load(d):
    out = {}
    for f in Path(d).glob("*.jsonl"):
        for r in map(json.loads, open(f)):
            out[(f.stem, r["key"])] = r
    return out


def main():
    base, tuned = load(sys.argv[1]), load(sys.argv[2])
    keys = [k for k in tuned if k in base]
    same = sum(base[k]["response"] == tuned[k]["response"] for k in keys)
    print(f"matched {len(keys)}; identical {same} ({same / max(len(keys), 1):.0%})")
    for name, d in (("base", base), ("tuned", tuned)):
        rs = [d[k] for k in keys]
        print(f"{name:5s} mean chars {sum(len(r['response']) for r in rs) / max(len(rs), 1):.0f}, "
              f"empty {sum(not r['response'].strip() for r in rs)}, "
              f"think tags {sum('<think>' in r['response'] or '</think>' in r['response'] for r in rs)}, "
              f"length-stopped {sum(r['finish_reason'] == 'length' for r in rs)}")
    for k in keys[:2]:
        print("\n---", k, "\nBASE :", base[k]["response"][:300], "\nTUNED:", tuned[k]["response"][:300])


if __name__ == "__main__":
    main()
