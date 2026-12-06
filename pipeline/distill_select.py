"""v3 step 2 (CPU, .venv-tools): build the v3 training sets from base-model samples that pass every check.

Per training row (same rows, same pairing as v1/v2): keep the base-model samples that stopped on their own, have at
least 80 chars, do not loop, are at most 5,000 chars, pass the benchmark checker on all of the row's constraints, and (native rows)
are in the row's language. Pick one at random (seeded). If none passes, keep the Adaptive Data completion.
The same rule applies to both arms. Writes data/train/{arm}-v3.jsonl and .csv, and prints the source mix.

  .venv-tools/bin/python pipeline/distill_select.py
"""
import collections
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from ifcheck import verify  # noqa: E402
from score import is_loop  # noqa: E402
from verify_translated import MAX_CHARS, in_language  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def ok(row, text, finish):
    if finish != "stop" or len(text.strip()) < 80 or len(text) > MAX_CHARS or is_loop(text):
        return False
    if row["lang"] != "en" and row["kind"] == "native" and not in_language(text, row["lang"]):
        return False
    return verify(f"{row['lang']}-{row['row_id']}", row["prompt"], text, row["instruction_id_list"], row["kwargs"])[0]


def main():
    samples = {r["prompt"]: r["samples"] for r in map(json.loads, open(ROOT / "data" / "distill" / "samples.jsonl"))}
    for arm in ("localize", "translate"):
        rows = [json.loads(l) for l in open(ROOT / "data" / "train" / f"{arm}.jsonl")]
        src, n_pass = collections.Counter(), collections.defaultdict(list)
        out = []
        for r in rows:
            good = [s["text"] for s in samples[r["prompt"]] if ok(r, s["text"], s["finish_reason"])]
            n_pass[r["lang"]].append(len(good))
            rng = random.Random(f"v3-{r['lang']}-{r['row_id']}")  # no arm: shared English rows get the same pick
            if good:
                r = dict(r, completion=rng.choice(good), source="base_sample")
            else:
                r = dict(r, source="adaptive_data")
            src[(r["lang"], r["source"])] += 1
            out.append(r)
        with open(ROOT / "data" / "train" / f"{arm}-v3.jsonl", "w") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(ROOT / "data" / "train" / f"{arm}-v3.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prompt", "completion"])
            w.writerows([[r["prompt"], r["completion"]] for r in out])
        share = sum(v for (l, s), v in src.items() if s == "base_sample") / len(out)
        print(f"{arm}: {len(out)} rows, base-sample share {share:.1%}")
        for lang in sorted(n_pass):
            k = n_pass[lang]
            print(f"  {lang}: base sample used {src[(lang, 'base_sample')]}/{len(k)}, "
                  f"mean passing samples {sum(k) / len(k):.2f}")


if __name__ == "__main__":
    main()
