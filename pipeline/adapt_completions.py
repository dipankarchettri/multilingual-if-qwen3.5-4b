"""Generate English completions for composed prompts with Adaptive Data (datasets.adapt).

Recipes are set explicitly: no prompt rephrasing (it would change constraint text), no dedup, no reasoning
traces. A blueprint (system prompt) asks the generator to obey every constraint. Output is joined back to the
composed rows by exact prompt text in pipeline/verify_english.py.

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/adapt_completions.py \
      data/pipeline/pilot_composed.jsonl data/pipeline/pilot_completions.jsonl --key pilot-v1 [--estimate-only]
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path

from adaption import Adaption

from api import with_retry

BLUEPRINT = (
    "You write reference answers for an instruction-following dataset. Obey every explicit constraint in the "
    "request exactly: numbers of sentences, words, paragraphs, bullet points, highlighted sections, placeholders "
    "and sections; letter case; punctuation rules such as no commas; quotation marks; titles in double angular "
    "brackets; JSON-only output; postscripts; required ending phrases; paragraph separators. Count carefully. "
    "Write the answer in English. Keep it focused and finish naturally; never pad, never repeat yourself. "
    "Output only the answer itself: no preamble, no notes about the constraints, no closing remarks."
)
RECIPES = {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("composed")
    ap.add_argument("out")
    ap.add_argument("--key", required=True, help="idempotency key suffix, e.g. pilot-v1")
    ap.add_argument("--estimate-only", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.composed)]
    c = Adaption()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"composed-{a.key}.csv"
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prompt"])
            w.writerows([[r["prompt"]] for r in rows])
        up = c.datasets.upload_file(p, name=f"mif-composed-{a.key}")
    c.datasets.wait_for_completion(up.dataset_id, timeout=1800)
    kw = dict(column_mapping={"prompt": "prompt"}, recipe_specification={"recipes": RECIPES},
              brand_controls={"blueprint": BLUEPRINT}, training_type="instruction_dataset")
    est = with_retry(c.datasets.adapt, up.dataset_id, estimate=True, **kw)
    print(f"dataset {up.dataset_id}: {len(rows)} rows, estimate {est.estimated_credits_consumed} credits, "
          f"~{est.estimated_minutes} min")
    if a.estimate_only:
        return
    r = with_retry(c.datasets.adapt, up.dataset_id, job_specification={"idempotency_key": f"mif-adapt-{a.key}"}, **kw)
    print("run", r.run_id, "->", r.dataset_id)
    c.datasets.wait_for_completion(r.dataset_id, timeout=6 * 3600)
    c.datasets.download(r.dataset_id, file_format="jsonl").write_to_file(a.out)
    n = sum(1 for _ in open(a.out))
    print(f"downloaded {n} rows -> {a.out}; credits charged ~{r.estimated_credits_consumed}")


if __name__ == "__main__":
    main()
