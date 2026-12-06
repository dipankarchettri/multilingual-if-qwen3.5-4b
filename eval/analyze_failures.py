"""Per-instruction-id strict pass rates for a scored run: English vs non-English primary files.
Shows where training can pay off (largest gaps, most frequent failures).

  .venv-tools/bin/python eval/analyze_failures.py results/qwen35-4b-base-r1
"""
import collections
import contextlib
import io
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402  (applies the scorer patches)

rdir = Path(sys.argv[1])
ddir = score.ROOT / "data" / "marco"
stat = collections.defaultdict(lambda: {"en": [0, 0], "xx": [0, 0]})
lang_fail = {}
for rp in sorted(rdir.glob("*.jsonl")):
    s = rp.stem
    if s.endswith("_mt"):
        continue
    side = "en" if s == "en" else "xx"
    resp = {json.loads(l)["prompt"]: json.loads(l)["response"] for l in open(rp)}
    n_lang = [0, 0]
    with contextlib.redirect_stdout(io.StringIO()):
        for i in score.read_inputs(ddir / rp.name):
            if i.prompt not in resp:
                continue
            random.seed(i.key)
            o = score.em.test_instruction_following_strict(i, resp)
            for iid, ok in zip(o.instruction_id_list, o.follow_instruction_list):
                stat[iid][side][0] += ok
                stat[iid][side][1] += 1
                if iid == "language:response_language":
                    n_lang[0] += ok
                    n_lang[1] += 1
    if n_lang[1]:
        lang_fail[s] = (round(1 - n_lang[0] / n_lang[1], 3), n_lang[1])

rows = []
for iid, d in stat.items():
    en = d["en"][0] / d["en"][1] if d["en"][1] else None
    xx = d["xx"][0] / d["xx"][1] if d["xx"][1] else None
    rows.append((iid, en, xx, d["xx"][1], d["xx"][1] - d["xx"][0]))
rows.sort(key=lambda r: -r[4])
print(f"{'instruction id':45s} {'en':>6s} {'non-en':>7s} {'n non-en':>9s} {'fails':>6s}")
for iid, en, xx, n, f in rows:
    print(f"{iid:45s} {en if en is None else round(en, 3)!s:>6s} {xx if xx is None else round(xx, 3)!s:>7s} {n:9d} {f:6d}")
tot = sum(r[4] for r in rows)
print(f"\ntotal non-en instruction failures: {tot}")
print("\nresponse_language failure rate per file (rate, n):")
print(json.dumps(dict(sorted(lang_fail.items(), key=lambda kv: -kv[1][0])), indent=0))
