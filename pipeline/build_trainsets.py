"""Build the paired Localize and Translate training sets.

Both arms hold exactly the same (lang, row_id) pairs: a row enters only if it passed verification in BOTH arms,
so the arms differ only in how the text was carried into the language. The verified English rows go into
both arms unchanged. Output: data/train/{arm}.jsonl (full metadata) and data/train/{arm}.csv (prompt, completion).

  .venv-tools/bin/python pipeline/build_trainsets.py
"""
import collections
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D, OUT = ROOT / "data" / "pipeline", ROOT / "data" / "train"


def load(p):
    return [json.loads(l) for l in open(p)]


def main():
    en = load(D / "all_verified.jsonl")
    arms = {a: {(r["lang"], r["row_id"]): r for r in load(D / f"main_{a}_verified.jsonl")}
            for a in ("localize", "translate")}
    keys = sorted(set(arms["localize"]) & set(arms["translate"]))
    OUT.mkdir(exist_ok=True)
    for arm, rows in arms.items():
        out = [{"row_id": r["row_id"], "lang": "en", "arm": arm, "kind": r["kind"], "prompt": r["prompt"],
                "completion": r["completion"], "instruction_id_list": r["instruction_id_list"],
                "kwargs": r["kwargs"]} for r in en]
        out += [rows[k] for k in keys]
        random.Random(f"shuffle-{arm}").shuffle(out)
        with open(OUT / f"{arm}.jsonl", "w") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(OUT / f"{arm}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prompt", "completion"])
            w.writerows([[r["prompt"], r["completion"]] for r in out])
        by = collections.Counter(r["lang"] for r in out)
        print(f"{arm}: {len(out)} rows, by lang {dict(sorted(by.items()))}")


if __name__ == "__main__":
    main()
