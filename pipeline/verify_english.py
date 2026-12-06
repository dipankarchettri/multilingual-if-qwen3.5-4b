"""Join generated English completions to composed rows (exact prompt) and keep only rows that pass every
constraint under the benchmark checker. Also drops over-long answers (runaway generations are the base
model's main low-resource failure; we want short answers that stop).

  .venv-tools/bin/python pipeline/verify_english.py data/pipeline/pilot_composed.jsonl \
      data/pipeline/pilot_completions.jsonl data/pipeline/pilot_verified.jsonl
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ifcheck import verify  # noqa: E402

MAX_CHARS = 4000


def text_of(r, side):
    return r.get(f"enhanced_{side}") or r.get(f"original_{side}") or r.get(side) or ""


def main():
    comp_path, gen_path, out_path = sys.argv[1:4]
    composed = {r["prompt"]: r for r in map(json.loads, open(comp_path))}
    stats = collections.Counter()
    fail_by_iid = collections.Counter()
    out = []
    for g in map(json.loads, open(gen_path)):
        src = g.get("original_prompt") or g.get("prompt")
        row = composed.get(src)
        if row is None:
            stats["unmatched_prompt"] += 1
            continue
        if (g.get("enhanced_prompt") or src) != src:
            stats["prompt_rewritten"] += 1
        resp = text_of(g, "completion").strip()
        if not resp:
            stats["empty"] += 1
            continue
        if len(resp) > MAX_CHARS:
            stats["too_long"] += 1
            continue
        ok, per = verify(row["row_id"], row["prompt"], resp, row["instruction_id_list"], row["kwargs"])
        for iid, good in zip(row["instruction_id_list"], per):
            fail_by_iid[iid] += not good
        if not ok:
            stats["failed_constraints"] += 1
            continue
        stats["kept"] += 1
        out.append({**row, "completion": resp})
    with open(out_path, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["composed"] = len(composed)
    print(json.dumps(dict(stats), indent=1))
    print("failures by instruction:", dict(fail_by_iid.most_common()))
    print("kept by kind:", dict(collections.Counter(r["kind"] for r in out)))


if __name__ == "__main__":
    main()
