"""Check every sampled answer once and cache the verdicts (pass/fail + reason) for v4 SFT and DPO building.

  .venv-tools/bin/python pipeline/check_samples.py data/distill/samples.jsonl data/distill/checks.jsonl
Output per prompt: {"prompt", "lang", "kind", "row_id", "ok": [bool per sample], "why": [reason per sample]}
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from ifcheck import verify  # noqa: E402
from score import is_loop  # noqa: E402
from verify_translated import MAX_CHARS, in_language  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def verdict(row, text, finish):
    if finish != "stop":
        return "length"
    if is_loop(text):
        return "loop"
    if len(text.strip()) < 80 or len(text) > MAX_CHARS:
        return "size"
    if row["lang"] != "en" and row["kind"] == "native" and not in_language(text, row["lang"]):
        return "language"
    if not verify(f"{row['lang']}-{row['row_id']}", row["prompt"], text, row["instruction_id_list"], row["kwargs"])[0]:
        return "constraint"
    return "ok"


def main():
    src, dst = sys.argv[1], sys.argv[2]
    rows = {}
    for arm in ("localize", "translate"):
        for r in map(json.loads, open(ROOT / "data" / "train" / f"{arm}.jsonl")):
            rows.setdefault(r["prompt"], r)
    with open(dst, "w") as f:
        for s in map(json.loads, open(src)):
            r = rows[s["prompt"]]
            why = [verdict(r, x["text"], x["finish_reason"]) for x in s["samples"]]
            f.write(json.dumps({"prompt": s["prompt"], "lang": r["lang"], "kind": r["kind"], "row_id": r["row_id"],
                                "ok": [w == "ok" for w in why], "why": why}, ensure_ascii=False) + "\n")
    print("wrote", dst)


if __name__ == "__main__":
    main()
