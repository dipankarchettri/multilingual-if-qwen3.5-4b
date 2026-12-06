"""Score Marco-Bench-MIF responses with the vendored multilingual IFEval checker.

Runs in .venv-tools. Fixes applied here (vendored code is untouched):
  - flat imports: third_party/instruction_following_eval is put on sys.path
  - nltk >= 3.9 refuses pickles: sentence tokenizer patched to punkt_tab (in ~/nltk_data)
  - langdetect is seeded so the response_language check is deterministic
  - the checker's per-prompt print() is silenced
  - random is seeded per prompt key: some benchmark rows carry invalid kwargs (e.g. letter "#"),
    and the checker then falls back to random.choice; seeding makes scores reproducible

Example:
  .venv-tools/bin/python eval/score.py results/gemma3-4b-base
  .venv-tools/bin/python eval/score.py results/gemma3-4b-tuned --compare results/gemma3-4b-base
"""
import argparse
import collections
import contextlib
import io
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "instruction_following_eval"))

import langdetect  # noqa: E402
import nltk  # noqa: E402

langdetect.DetectorFactory.seed = 0
try:
    nltk.data.find("tokenizers/punkt_tab/english/")
except LookupError:  # default private location (~/nltk_data); nltk refuses group-writable dirs
    nltk.download("punkt_tab", quiet=True)

import evaluation_main as em  # noqa: E402
import instructions_util  # noqa: E402

_punkt = nltk.tokenize.PunktTokenizer("english")
instructions_util._get_sentence_tokenizer = lambda: _punkt


def read_inputs(data_path):
    """Like em.read_prompt_list, but skips malformed lines (zh_local.jsonl has one upstream)."""
    inputs = []
    with open(data_path) as f:
        for line in f:
            try:
                ex = json.loads(line)
            except json.JSONDecodeError:
                continue
            inputs.append(em.InputExample(key=ex["key"], instruction_id_list=ex["instruction_id_list"],
                                          prompt=ex["prompt"], kwargs=ex["kwargs"]))
    return inputs


def is_loop(text, window=2000, chunk=20):
    """Degenerate repetition: under half of the 20-char chunks in the tail are distinct."""
    seg = text[-window:]
    chunks = [seg[i:i + chunk] for i in range(0, len(seg) - chunk, chunk)]
    return len(chunks) >= 10 and len(set(chunks)) / len(chunks) < 0.5


def score_file(data_path, resp_path):
    inputs = read_inputs(data_path)
    resp = {}
    meta = {}
    with open(resp_path) as f:
        for line in f:
            r = json.loads(line)
            resp[r["prompt"]] = r["response"]
            meta[r["prompt"]] = r
    inputs = [i for i in inputs if i.prompt in resp]
    if not inputs:
        return None
    res = {}
    fam = collections.defaultdict(lambda: [0, 0])
    for name, fn in [("strict", em.test_instruction_following_strict), ("loose", em.test_instruction_following_loose)]:
        with contextlib.redirect_stdout(io.StringIO()):
            outs = []
            for i in inputs:
                random.seed(i.key)
                outs.append(fn(i, resp))
        res[f"prompt_{name}"] = sum(o.follow_all_instructions for o in outs) / len(outs)
        flat = [x for o in outs for x in o.follow_instruction_list]
        res[f"inst_{name}"] = sum(flat) / len(flat)
        if name == "strict":
            for o in outs:
                for iid, ok in zip(o.instruction_id_list, o.follow_instruction_list):
                    k = iid.split(":")[0]
                    fam[k][0] += ok
                    fam[k][1] += 1
    res["n"] = len(inputs)
    res["truncated"] = sum(meta[i.prompt].get("finish_reason") == "length" for i in inputs) / len(inputs)
    res["looped"] = sum(is_loop(resp[i.prompt]) for i in inputs) / len(inputs)
    res["families_strict"] = {k: round(v[0] / v[1], 4) for k, v in sorted(fam.items())}
    return res


def aggregate(per):
    primary = [s for s in per if s != "en" and not s.endswith("_mt")]
    keys = ["prompt_strict", "prompt_loose", "inst_strict", "inst_loose", "truncated", "looped"]
    agg = {"primary_files": primary}
    agg["avg_excl_en"] = {k: sum(per[s][k] for s in primary) / len(primary) for k in keys} if primary else None
    agg["en"] = {k: per["en"][k] for k in keys} if "en" in per else None
    gaps = {}
    for s in per:
        if s.endswith("_mt"):
            loc = s[:-3] + "_local"
            if loc in per:
                gaps[s[:-3]] = round(per[loc]["prompt_strict"] - per[s]["prompt_strict"], 4)
    agg["local_minus_mt_prompt_strict"] = gaps
    return agg


def to_md(per, agg, compare=None):
    lines = ["| file | n | prompt strict | prompt loose | inst strict | inst loose | truncated | looped |" +
             (" delta prompt strict |" if compare else ""),
             "|---|---|---|---|---|---|---|---|" + ("---|" if compare else "")]
    for s in sorted(per):
        r = per[s]
        row = f"| {s} | {r['n']} | {r['prompt_strict']:.3f} | {r['prompt_loose']:.3f} | {r['inst_strict']:.3f} | {r['inst_loose']:.3f} | {r['truncated']:.3f} | {r.get('looped', 0):.3f} |"
        if compare:
            c = compare["per_file"].get(s)
            row += f" {r['prompt_strict'] - c['prompt_strict']:+.3f} |" if c else " n/a |"
        lines.append(row)
    if agg["avg_excl_en"]:
        a = agg["avg_excl_en"]
        row = f"| **avg excl. en** | | {a['prompt_strict']:.3f} | {a['prompt_loose']:.3f} | {a['inst_strict']:.3f} | {a['inst_loose']:.3f} | {a['truncated']:.3f} | {a['looped']:.3f} |"
        if compare and compare["aggregate"].get("avg_excl_en"):
            row += f" {a['prompt_strict'] - compare['aggregate']['avg_excl_en']['prompt_strict']:+.3f} |"
        lines.append(row)
    if agg["local_minus_mt_prompt_strict"]:
        lines += ["", "Localized minus machine-translated test files (prompt strict): " +
                  ", ".join(f"{k} {v:+.3f}" for k, v in sorted(agg["local_minus_mt_prompt_strict"].items()))]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("responses_dir")
    p.add_argument("--data-dir", default=str(ROOT / "data" / "marco"))
    p.add_argument("--compare", default=None, help="another responses dir with summary.json (e.g. the base model)")
    a = p.parse_args()
    rdir, ddir = Path(a.responses_dir), Path(a.data_dir)
    per = {}
    for rp in sorted(rdir.glob("*.jsonl")):
        dp = ddir / rp.name
        if dp.exists():
            r = score_file(dp, rp)
            if r:
                per[rp.stem] = r
                print(f"{rp.stem:10s} n={r['n']:4d} prompt_strict={r['prompt_strict']:.3f} inst_strict={r['inst_strict']:.3f} trunc={r['truncated']:.3f} loop={r['looped']:.3f}")
    if not per:
        sys.exit("no scorable response files found")
    agg = aggregate(per)
    meta_path = rdir / "meta.json"
    summary = {"meta": json.loads(meta_path.read_text()) if meta_path.exists() else None,
               "per_file": per, "aggregate": agg}
    (rdir / "summary.json").write_text(json.dumps(summary, indent=2))
    compare = json.loads((Path(a.compare) / "summary.json").read_text()) if a.compare else None
    (rdir / "summary.md").write_text(to_md(per, agg, compare))
    print(f"\nwrote {rdir / 'summary.json'} and summary.md")
    if agg["avg_excl_en"]:
        print("avg excl. en prompt_strict = %.3f" % agg["avg_excl_en"]["prompt_strict"])


if __name__ == "__main__":
    main()
