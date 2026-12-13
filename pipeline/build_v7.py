"""v7: DPO on top of the released v6 adapter, from preference pairs we already have (no new generation).

Why: v3, v4 and v6 (SFT on passing answers only) all land at 0.646 on Marco, while the best answer of any of our
five models passes 0.771 of prompts. The model can write passing answers; it does not do so reliably. DPO also
learns from the failing answers. AutoScientist alignment needs at least 12,000 pairs (v4 had 4,203 with one pair
per prompt), so here every failing sample becomes a pair with a passing sample for the same prompt.

Pairs: prompts with at least one passing and one failing sample, from
  - the v4 pool: base-model samples + v3 resamples of hard prompts (verdicts cached by check_samples.py)
  - the v6 samples (pooled-v4 adapter on the new-rule-type prompts), checked here with distill_select.ok
chosen = a passing sample for that prompt (cycled, seeded), rejected = each distinct failing sample.

Pre-registered (2026-12-14, before any v7 result):
  dev gate: Marco eval only if v7 beats pooled-v6 on dev5 (all-primary delta > 0).
  ship v7 instead of v6 only if, on Marco vs pooled-v6: all-29 delta > 0; held-out langs CI upper bound > 0 (not
  significantly worse); English prompt-strict not down by more than 0.02; loop rate not up by more than 0.01.
  Added 2026-12-14, still before any v7 result (Visualize audit found rule-passing answers that skip the task):
  also require the share of Marco answers (29 primary files) under 200 characters to be no more than 2 points
  above pooled-v6's.
  Otherwise pooled-v6 stays released and v7 is reported as a tested result. Hard stop: Dec 15 evening.

  .venv-tools/bin/python pipeline/build_v7.py      -> data/train/dpo-v7.{jsonl,csv}
"""
import collections
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v4 import load_pool  # noqa: E402
from distill_select import ok  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "data" / "train"


def main():
    meta = {}
    for arm in ("localize", "translate"):
        for r in map(json.loads, open(T / f"{arm}.jsonl")):
            meta.setdefault(r["prompt"], r["lang"])
    pool = load_pool()
    groups = {p: ([t for t, _, _ in v["ok"]], [(t, why) for t, why, _ in v["bad"]], "v4pool") for p, v in pool.items()}
    v6rows = {json.loads(l)["prompt"]: json.loads(l) for l in open(ROOT / "data" / "v6" / "prompts.jsonl")}
    for l in open(ROOT / "data" / "v6" / "samples.jsonl"):
        d = json.loads(l)
        r = v6rows.get(d["prompt"])
        if not r:
            continue
        good, bad = [], []
        for s in d["samples"]:
            (good if ok(r, s["text"], s["finish_reason"]) else bad).append(s["text"])
        groups[d["prompt"]] = (good, [(t, "fail") for t in bad], "v6")
        meta[d["prompt"]] = r["lang"]
    pairs, stat = [], collections.Counter()
    for p, (good, bad, src) in groups.items():
        if not good or not bad:
            continue
        rng = random.Random(f"v7-{p}")
        good = list(dict.fromkeys(good))
        rng.shuffle(good)
        seen = set()
        for i, (t, why) in enumerate(bad):
            if t in seen or t in good:
                continue
            seen.add(t)
            pairs.append({"lang": meta.get(p, "?"), "source": src, "rejected_reason": why, "prompt": p,
                          "chosen": good[i % len(good)], "rejected": t})
            stat[(src, why)] += 1
    random.Random("v7-shuffle").shuffle(pairs)
    with open(T / "dpo-v7.jsonl", "w") as f:
        for x in pairs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(T / "dpo-v7.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "chosen", "rejected"])
        w.writerows([[x["prompt"], x["chosen"], x["rejected"]] for x in pairs])
    print(f"{len(pairs)} pairs from {len({x['prompt'] for x in pairs})} prompts")
    print("by source/reason", dict(stat))
    print("by lang", dict(collections.Counter(x["lang"] for x in pairs)))


if __name__ == "__main__":
    main()
