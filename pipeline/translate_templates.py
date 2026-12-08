"""Translate the v5 constraint templates with Adaptive Data Translate (12 trained + 4 dev-only languages).

Keeps a translation only if every placeholder of the English template survives exactly once.
Output: data/v5/templates.json  {lang: {key: {split: [text or null, ...]}}}  (en = the English originals)

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/translate_templates.py
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

from adaption import Adaption

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api import with_retry  # noqa: E402
from v5_templates import PLACEHOLDERS, T, all_templates  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "v5"
LANGS = "sw,yo,kk,bn,ur,ko,ja,pl,tr,el,uk,ar,de,cs,hu,vi".split(",")


def placeholders_ok(src, dst):
    return all(dst.count(p) == src.count(p) for p in PLACEHOLDERS)


def main():
    D.mkdir(parents=True, exist_ok=True)
    raw = D / "templates_translate_raw.jsonl"
    rows = list(all_templates())
    if not raw.exists():
        c = Adaption()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "templates.csv"
            with open(p, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["prompt", "completion"])
                w.writerows([[t, "-"] for _, _, _, t in rows])
            up = c.datasets.upload_file(p, name="mif-v5-templates", processing_mode="raw",
                                        column_mapping={"prompt": "prompt", "completion": "completion"})
        c.datasets.wait_for_completion(up.dataset_id, timeout=1800)
        call = lambda **k: c.datasets.translate(up.dataset_id, sample_rate=1.0, languages=LANGS, **k)  # noqa: E731
        est = with_retry(call, estimate=True)
        print(f"translate estimate {est.estimated_credits_consumed} credits", flush=True)
        t = with_retry(call, idempotency_key="mif-translate-v5-templates-v1")
        print("translate ->", t.dataset_id, flush=True)
        c.datasets.wait_for_completion(t.dataset_id, timeout=3 * 3600)
        c.datasets.download(t.dataset_id, file_format="jsonl").write_to_file(raw)
    gen = [json.loads(l) for l in open(raw)]
    originals = {g["translation_join_id"]: (g.get("original_prompt") or g.get("prompt") or "").strip()
                 for g in gen if g.get("target_language_code") == "original"}
    by_text = {t: (k, s, i) for k, s, i, t in rows}
    out = {"en": {k: {s: list(v) for s, v in d.items()} for k, d in T.items()}}
    for lang in LANGS:
        out[lang] = {k: {s: [None] * len(v) for s, v in d.items()} for k, d in T.items()}
    kept = dropped = 0
    for g in gen:
        if g.get("target_language_code") == "original":
            continue
        src = originals.get(g.get("translation_join_id"), "")
        if src not in by_text:
            continue
        k, s, i = by_text[src]
        lang = g["target_language_code"].split("-")[0].lower()
        text = (g.get("enhanced_prompt") or g.get("original_prompt") or "").strip()
        if lang in out and text and placeholders_ok(src, text):
            out[lang][k][s][i] = text
            kept += 1
        else:
            dropped += 1
    (D / "templates.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"kept {kept}, dropped {dropped} -> {D / 'templates.json'}")
    for lang in LANGS:
        miss = [k for k, d in out[lang].items() if not any(d["train"])]
        if miss:
            print(f"  {lang}: no train template for {miss}")


if __name__ == "__main__":
    main()
