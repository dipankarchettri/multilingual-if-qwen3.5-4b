"""Build the v4 SFT set (both arms pooled) and the DPO preference pairs from all checked samples.

Candidates per prompt: base-model samples (data/distill/samples.jsonl) plus v3-model samples for hard prompts
(data/distill/samples_v3hard.jsonl), each with a cached verdict (pipeline/check_samples.py).
SFT row: a passing candidate (seeded pick), else the Adaptive Data completion. English rows appear once.
DPO pair: chosen = the SFT pick, rejected = a failing candidate for the same prompt (constraint failures first,
then length / loop / language / size). Only prompts with at least one pass and one fail make a pair.

  .venv-tools/bin/python pipeline/build_v4.py
"""
import collections
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "data" / "distill"
ORDER = {"constraint": 0, "length": 1, "loop": 2, "language": 3, "size": 4}


def load_pool():
    pool = collections.defaultdict(lambda: {"ok": [], "bad": []})
    for s_path, c_path, src in (("samples.jsonl", "checks.jsonl", "base"),
                                ("samples_v3hard.jsonl", "checks_v3hard.jsonl", "v3")):
        if not (DS / c_path).exists():
            continue
        for s, c in zip(map(json.loads, open(DS / s_path)), map(json.loads, open(DS / c_path))):
            assert s["prompt"] == c["prompt"]
            for x, why in zip(s["samples"], c["why"]):
                (pool[s["prompt"]]["ok"] if why == "ok" else pool[s["prompt"]]["bad"]).append((x["text"], why, src))
    return pool


def write(path, header, rows):
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    pool = load_pool()
    rows, seen = [], set()
    for arm in ("localize", "translate"):
        for r in map(json.loads, open(ROOT / "data" / "train" / f"{arm}.jsonl")):
            if r["prompt"] not in seen:
                seen.add(r["prompt"])
                rows.append(dict(r, arm=arm if r["lang"] != "en" else "both"))
    sft, dpo, src = [], [], collections.Counter()
    for r in rows:
        rng = random.Random(f"v4-{r['lang']}-{r['row_id']}-{r['arm']}")
        p = pool[r["prompt"]]
        if p["ok"]:
            text, _, s = rng.choice(p["ok"])
            src[(r["lang"], s)] += 1
        else:
            text, s = r["completion"], "adaptive_data"
            src[(r["lang"], s)] += 1
        sft.append(dict(r, completion=text, source=s))
        if p["ok"] and p["bad"]:
            bad = sorted(p["bad"], key=lambda b: ORDER[b[1]])
            dpo.append({"row_id": r["row_id"], "lang": r["lang"], "arm": r["arm"], "prompt": r["prompt"],
                        "chosen": text, "rejected": bad[0][0], "rejected_reason": bad[0][1]})
    random.Random("v4-shuffle").shuffle(sft)
    random.Random("v4-shuffle-dpo").shuffle(dpo)
    out = ROOT / "data" / "train"
    with open(out / "pooled-v4.jsonl", "w") as f:
        for r in sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write(out / "pooled-v4", ["prompt", "completion"], [[r["prompt"], r["completion"]] for r in sft])
    with open(out / "dpo-v4.jsonl", "w") as f:
        for r in dpo:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write(out / "dpo-v4", ["prompt", "chosen", "rejected"], [[r["prompt"], r["chosen"], r["rejected"]] for r in dpo])
    n = len(sft)
    print(f"SFT pooled: {n} rows; sources", dict(collections.Counter(s for (_, s) in src.elements())))
    for lang in sorted({l for l, _ in src}):
        tot = sum(v for (l, _), v in src.items() if l == lang)
        print(f"  {lang}: adaptive_data fallback {src[(lang, 'adaptive_data')]}/{tot}, v3 samples {src[(lang, 'v3')]}")
    print(f"DPO pairs: {len(dpo)}; rejected reasons", dict(collections.Counter(r['rejected_reason'] for r in dpo)))


if __name__ == "__main__":
    main()
