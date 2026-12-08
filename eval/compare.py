"""Paired comparison of runs against base on Marco-Bench-MIF (prompt-level strict accuracy).

Per file: base vs each run, delta, loop rates. Macro average over the primary files (non-en, no _mt), split into
trained languages and held-out languages. 95% CI from a paired bootstrap over prompts, resampled within each
file so the macro average is preserved.

  .venv-tools/bin/python eval/compare.py results/qwen35-4b-base-g035 results/qwen35-4b-mif-localize [more runs]
"""
import contextlib
import io
import json
import os
import random
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import ROOT, em, is_loop, read_inputs  # noqa: E402

TRAINED = {"sw", "yo", "kk", "bn", "ur", "ko", "ja", "pl", "tr", "el", "uk", "ar"}


def per_prompt(run, stem):
    resp = {}
    for r in map(json.loads, open(Path(run) / f"{stem}.jsonl")):
        resp[r["prompt"]] = r["response"]
    data = Path(os.environ.get("MARCO_DIR", ROOT / "data" / "marco"))  # MARCO_DIR: score a dev set instead
    inputs = [i for i in read_inputs(data / f"{stem}.jsonl") if i.prompt in resp]
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for i in inputs:
            random.seed(i.key)
            out[i.key] = (em.test_instruction_following_strict(i, resp).follow_all_instructions, is_loop(resp[i.prompt]))
    return out


def lang(stem):
    return stem.split("_")[0]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def boot(diffs_by_file, n=2000, seed=0):
    rng = random.Random(seed)
    stats = sorted(mean(mean(rng.choices(d, k=len(d))) for d in diffs_by_file) for _ in range(n))
    return stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def main():
    base, runs = sys.argv[1], sys.argv[2:]
    stems = sorted(p.stem for p in Path(base).glob("*.jsonl") if p.stem != "en" and not p.stem.endswith("_mt"))
    B = {s: per_prompt(base, s) for s in stems}
    names = [Path(r).name.replace("qwen35-4b-mif-", "") for r in runs]
    R = [{s: per_prompt(r, s) for s in stems} for r in runs]
    hdr = "| file | trained | base | " + " | ".join(f"{n} | d" for n in names) + " | loop base | " + \
          " | ".join(f"loop {n}" for n in names) + " |"
    lines = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for s in stems:
        keys = [k for k in B[s] if all(k in r[s] for r in R)]
        b = mean([B[s][k][0] for k in keys])
        cells = [f"{s} | {'yes' if lang(s) in TRAINED else 'no'} | {b:.3f}"]
        for r in R:
            t = mean([r[s][k][0] for k in keys])
            cells.append(f"{t:.3f} | {t - b:+.3f}")
        cells.append(f"{mean([B[s][k][1] for k in keys]):.3f}")
        cells += [f"{mean([r[s][k][1] for k in keys]):.3f}" for r in R]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    for group, sel in (("all primary", stems), ("trained langs", [s for s in stems if lang(s) in TRAINED]),
                       ("held-out langs", [s for s in stems if lang(s) not in TRAINED])):
        bm = mean([mean([v[0] for v in B[s].values()]) for s in sel])
        parts = [f"**{group}** ({len(sel)} files): base {bm:.4f}"]
        for n, r in zip(names, R):
            diffs = []
            for s in sel:
                keys = [k for k in B[s] if k in r[s]]
                diffs.append([float(r[s][k][0]) - float(B[s][k][0]) for k in keys])
            d = mean(mean(x) for x in diffs)
            lo, hi = boot(diffs)
            parts.append(f"{n} {bm + d:.4f} (delta {d:+.4f}, 95% CI {lo:+.4f} to {hi:+.4f})")
        lines.append("; ".join(parts))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
