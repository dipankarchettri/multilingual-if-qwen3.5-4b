"""Annotated copy of the shipped training set (pooled-v6) for Adaption Visualize: one row per example with
language, arm (localize/translate), source, rule families and lengths, so the charts can slice coverage.
Uploaded raw (no adaptation). Output: data/train/pooled-v6-visualize.csv, id in data/train/dataset_ids-v6.json

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/visualize_export.py
"""
import ast
import csv
import json
import sys
from pathlib import Path

from adaption import Adaption

sys.path.insert(0, str(Path(__file__).resolve().parent))
from launch_v4 import upload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "data" / "train"
NAME = "pooled-v6-visualize-tagged"
# raw uploads keep only prompt/completion, so the labels go in a one-line header at the top of the prompt


def as_list(x):
    return x if isinstance(x, list) else ast.literal_eval(x)


def main():
    out = T / f"{NAME}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion", "language", "arm", "prompt_kind", "source", "v6_rule_type",
                    "rule_families", "rules", "n_rules", "prompt_chars", "completion_chars"])
        for l in open(T / "pooled-v6.jsonl"):
            r = json.loads(l)
            ids = as_list(r["instruction_id_list"])
            fams = sorted({i.split(":")[0] for i in ids})
            tag = (f"[language={r['lang']} arm={r['arm']} source={r['source']} v6_rule_type={r.get('v6_type') or 'none'} "
                   f"rule_families={'|'.join(fams)} n_rules={len(ids)}]")
            w.writerow([tag + "\n" + r["prompt"], r["completion"], r["lang"], r["arm"], r["kind"], r["source"],
                        r.get("v6_type", ""), "|".join(fams), "|".join(ids), len(ids),
                        len(r["prompt"]), len(r["completion"])])
    print("wrote", out, flush=True)
    ids_path = T / "dataset_ids-v6.json"
    ids = json.loads(ids_path.read_text())
    if NAME not in ids:
        ids[NAME] = upload(Adaption(), f"mif-{NAME}", out, {"prompt": "prompt", "completion": "completion"})
        ids_path.write_text(json.dumps(ids, indent=1))
    print(NAME, ids[NAME])


if __name__ == "__main__":
    main()
