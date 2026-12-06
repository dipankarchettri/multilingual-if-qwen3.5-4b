"""Localize or Translate verified English (prompt, completion) pairs into the training languages.

One call per arm with every language in it (one idempotency key per arm). The output carries the English
originals too (target_language == "original"); pipeline/verify_translated.py joins through
translation_join_id.

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/expand_languages.py \
      localize data/pipeline/pilot_verified.jsonl data/pipeline/pilot_localize.jsonl --langs sw,yo --key pilot-v1
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path

from adaption import Adaption

from api import with_retry

# Localize country per language (first accepted country in the Gate-1 preflight)
COUNTRY = {"ar": "SA", "bn": "BD", "cs": "CZ", "de": "DE", "el": "GR", "es": "ES", "fr": "FR", "hu": "HU",
           "id": "ID", "it": "IT", "ja": "JP", "kk": "KZ", "ko": "KR", "ms": "MY", "nl": "NL", "pl": "PL",
           "pt": "BR", "ro": "RO", "ru": "RU", "sw": "KE", "th": "TH", "tr": "TR", "uk": "UA", "ur": "PK",
           "vi": "VN", "yo": "NG", "zh": "CN"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["localize", "translate"])
    ap.add_argument("verified")
    ap.add_argument("out")
    ap.add_argument("--langs", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--estimate-only", action="store_true")
    a = ap.parse_args()
    langs = a.langs.split(",")
    rows = [json.loads(l) for l in open(a.verified)]
    c = Adaption()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"verified-{a.key}.csv"
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prompt", "completion"])
            w.writerows([[r["prompt"], r["completion"]] for r in rows])
        up = c.datasets.upload_file(p, name=f"mif-verified-{a.key}", processing_mode="raw",
                                    column_mapping={"prompt": "prompt", "completion": "completion"})
    c.datasets.wait_for_completion(up.dataset_id, timeout=1800)
    if a.arm == "localize":
        call = lambda **k: c.datasets.localize(up.dataset_id, sample_rate=1.0,  # noqa: E731
                                               pairs=[{"country": COUNTRY[l], "language": l} for l in langs], **k)
    else:
        call = lambda **k: c.datasets.translate(up.dataset_id, sample_rate=1.0, languages=langs, **k)  # noqa: E731
    est = with_retry(call, estimate=True)
    print(f"{a.arm} {len(rows)} rows x {len(langs)} langs: estimate {est.estimated_credits_consumed} credits")
    if a.estimate_only:
        return
    r = with_retry(call, idempotency_key=f"mif-{a.arm}-{a.key}")
    print(a.arm, "->", r.dataset_id)
    c.datasets.wait_for_completion(r.dataset_id, timeout=6 * 3600)
    c.datasets.download(r.dataset_id, file_format="jsonl").write_to_file(a.out)
    print(f"downloaded {sum(1 for _ in open(a.out))} rows -> {a.out}")


if __name__ == "__main__":
    main()
