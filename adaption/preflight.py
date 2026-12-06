"""Gate-1 preflight against the Adaption API. Spends no credits (estimate=True only), apart
from creating one tiny raw dataset.

Checks, per Marco-Bench-MIF language:
  - is the language accepted by Translate?
  - is a (country, language) pair accepted by Localize?
  - estimated credits per added row for each
Also lists the AutoScientist models available to this account.

Usage (needs ADAPTION_API_KEY in the environment):
  .venv-tools/bin/python adaption/preflight.py                       # estimates only, no credits
  .venv-tools/bin/python adaption/preflight.py --live-localize-test  # + one real 5-row localize (a few credits)
Writes results/preflight.json and prints a table.

A control language (es) is estimated first. If it fails, the problem is the request or the
dataset, not language support, so the script stops and prints the error instead of a table.
The live test checks what Phase 2 depends on: do extra columns (row_id, instruction_id_list,
kwargs) survive Localize, and do numbers in constraint text ("exactly 3 bullet points") survive?
"""
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent

# Marco-Bench-MIF languages (en excluded) -> candidate countries for Localize, first is preferred
LANGS = {
    "ar": ["SA", "EG", "AE"], "bn": ["BD", "IN"], "cs": ["CZ"], "de": ["DE"], "el": ["GR"],
    "es": ["ES", "MX"], "fr": ["FR"], "he": ["IL"], "hu": ["HU"], "id": ["ID"], "it": ["IT"],
    "ja": ["JP"], "kk": ["KZ"], "ko": ["KR"], "ms": ["MY"], "ne": ["NP"], "nl": ["NL"],
    "pl": ["PL"], "pt": ["BR", "PT"], "ro": ["RO"], "ru": ["RU"], "sw": ["KE", "TZ"],
    "th": ["TH"], "tr": ["TR"], "uk": ["UA"], "ur": ["PK"], "vi": ["VN"], "yo": ["NG"],
    "zh": ["CN"],
}

LIVE_ROWS = [
    {"row_id": "t1", "prompt": "List three tips for saving water at home. Use exactly 3 bullet points.",
     "completion": "* Fix leaking taps.\n* Take shorter showers.\n* Reuse rinse water for plants.",
     "instruction_id_list": '["detectable_format:number_bullet_lists"]', "kwargs": '[{"num_bullets": 3}]'},
    {"row_id": "t2", "prompt": "Write a 2-paragraph note about a local market. Separate paragraphs with ***.",
     "completion": "The market opens at dawn.\n***\nBy noon the stalls are busy.",
     "instruction_id_list": '["length_constraints:number_paragraphs"]', "kwargs": '[{"num_paragraphs": 2}]'},
    {"row_id": "t3", "prompt": "Describe a festival in at least 40 words. Do not use any commas.",
     "completion": "The festival fills the streets with music and light and families walk together late into the night sharing food and stories while children watch the dancers move in bright clothes and the old songs echo between the houses until morning comes.",
     "instruction_id_list": '["length_constraints:number_words", "punctuation:no_comma"]', "kwargs": '[{"relation": "at least", "num_words": 40}, {}]'},
    {"row_id": "t4", "prompt": "Give a title for a story about a river, wrapped in double angular brackets like <<title>>.",
     "completion": "<<The River That Remembered>>",
     "instruction_id_list": '["detectable_format:title"]', "kwargs": '[{}]'},
    {"row_id": "t5", "prompt": "Answer in JSON: what are two benefits of trees?",
     "completion": '{"benefits": ["shade", "cleaner air"]}',
     "instruction_id_list": '["detectable_format:json_format"]', "kwargs": '[{}]'},
]

SEED = [
    ("Write a short note inviting a neighbour to a community clean-up. Use exactly 3 bullet points.",
     "* Join us this Saturday at 9am.\n* Gloves and bags are provided.\n* Tea afterwards at the park."),
    ("Describe your favourite local dish in under 50 words and wrap the whole answer in double quotes.",
     '"A warm bowl of lentil soup with lemon and fresh bread, simple and filling."'),
] * 10  # 20 rows; estimates scale with rows


def err_text(e):
    return f"{type(e).__name__}: {str(e)[:300]}"


def live_localize_test(client, td):
    """One real localize on 5 rows with extra columns. Costs a few credits."""
    path = Path(td) / "live_test.csv"
    cols = list(LIVE_ROWS[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(LIVE_ROWS)
    up = client.datasets.upload_file(path, name="preflight-live", processing_mode="raw",
                                     column_mapping={"prompt": "prompt", "completion": "completion"})
    client.datasets.wait_for_completion(up.dataset_id, timeout=900)
    r = client.datasets.localize(up.dataset_id, sample_rate=1.0, pairs=[{"country": "MX", "language": "es"}],
                                 idempotency_key="preflight-live-localize-v1")
    client.datasets.wait_for_completion(r.dataset_id, timeout=3600)
    out_path = ROOT / "results" / "preflight_live_localized.jsonl"
    client.datasets.download(r.dataset_id, file_format="jsonl").write_to_file(out_path)
    rows = [json.loads(line) for line in open(out_path)]
    columns = sorted({k for row in rows for k in row})
    text = json.dumps(rows, ensure_ascii=False)
    return {"source_dataset": up.dataset_id, "localized_dataset": r.dataset_id, "rows_returned": len(rows),
            "columns_returned": columns,
            "extra_columns_kept": [c for c in ["row_id", "instruction_id_list", "kwargs"] if c in columns],
            "numbers_present": {n: (n in text) for n in ["3", "2", "40"]},
            "credits_reported": r.estimated_credits_consumed, "file": str(out_path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-localize-test", action="store_true")
    args = ap.parse_args()
    if not os.environ.get("ADAPTION_API_KEY"):
        sys.exit("Set ADAPTION_API_KEY first (create one in the Adaption app).")
    client = Adaption()
    out = {"models": None, "translate": {}, "localize": {}}

    try:
        models = client.autoscientist.list_models()
        out["models"] = json.loads(models.model_dump_json())
    except Exception as e:
        out["models"] = err_text(e)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "preflight_seed.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prompt", "completion"])
            w.writerows(SEED)
        up = client.datasets.upload_file(path, name="preflight-seed", processing_mode="raw",
                                         column_mapping={"prompt": "prompt", "completion": "completion"})
    dataset_id = up.dataset_id
    client.datasets.wait_for_completion(dataset_id, timeout=900)
    out["dataset_id"] = dataset_id

    # control: a high-resource language must be accepted, otherwise the failure is not about languages
    try:
        client.datasets.translate(dataset_id, sample_rate=1.0, languages=["es"], estimate=True)
        client.datasets.localize(dataset_id, sample_rate=1.0, pairs=[{"country": "ES", "language": "es"}], estimate=True)
    except Exception as e:
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "preflight.json").write_text(json.dumps({**out, "control_error": err_text(e)}, indent=2, default=str))
        sys.exit(f"Control language (es) failed, so results would not reflect language support:\n  {err_text(e)}")

    for lang, countries in LANGS.items():
        try:
            r = client.datasets.translate(dataset_id, sample_rate=1.0, languages=[lang], estimate=True)
            out["translate"][lang] = {"ok": True, "credits": r.estimated_credits_consumed, "rows": r.estimated_new_rows}
        except Exception as e:
            out["translate"][lang] = {"ok": False, "error": err_text(e)}
        for c in countries:
            try:
                r = client.datasets.localize(dataset_id, sample_rate=1.0, pairs=[{"country": c, "language": lang}], estimate=True)
                out["localize"][lang] = {"ok": True, "country": c, "credits": r.estimated_credits_consumed, "rows": r.estimated_new_rows}
                break
            except Exception as e:
                out["localize"][lang] = {"ok": False, "tried": countries, "error": err_text(e)}

    if args.live_localize_test:
        with tempfile.TemporaryDirectory() as td:
            try:
                out["live_localize_test"] = live_localize_test(client, td)
            except Exception as e:
                out["live_localize_test"] = {"error": err_text(e)}

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "preflight.json").write_text(json.dumps(out, indent=2, default=str))

    print(f"{'lang':5s} {'translate':>22s} {'localize':>28s}")
    for lang in LANGS:
        t, l = out["translate"][lang], out["localize"][lang]
        ts = f"ok {t['credits']}/{t['rows']} rows" if t["ok"] else "REJECTED"
        ls = f"ok {l['country']} {l['credits']}/{l['rows']} rows" if l["ok"] else "REJECTED"
        print(f"{lang:5s} {ts:>22s} {ls:>28s}")
        for k, v in (("translate", t), ("localize", l)):
            if not v["ok"]:
                print(f"      {k} error: {v['error']}")
    if "live_localize_test" in out:
        print("\nLive localize test:", json.dumps(out["live_localize_test"], indent=2))
    n_loc = sum(v["ok"] for v in out["localize"].values())
    print(f"\nLocalize accepts {n_loc}/{len(LANGS)} Marco languages. Gate 1 needs >= 10 incl. several of: sw yo ne kk ur bn.")
    print("Full detail: results/preflight.json")


if __name__ == "__main__":
    main()
