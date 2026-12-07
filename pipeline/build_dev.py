"""Fresh dev set for choosing between v3 / v4 / DPO without touching Marco (no model has seen these prompts).

invent 60 new English tasks -> compose constraints (prefix d) -> drop tasks sharing an 8-gram with training tasks
or Marco en -> Translate prompts into 12 trained + 4 held-out languages -> data/dev/dev.jsonl
(row_id, lang, kind, prompt, instruction_id_list, kwargs). Costs about 6 (invent) + 10 (translate) credits.

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/build_dev.py
"""
import csv
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from adaption import Adaption

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api import with_retry  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "dev"
LANGS = "sw,yo,kk,bn,ur,ko,ja,pl,tr,el,uk,ar,de,cs,hu,vi".split(",")


def grams(text, n=8):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    D.mkdir(parents=True, exist_ok=True)
    c = Adaption()
    seeds = D / "dev_seeds.jsonl"
    if not seeds.exists():
        cfg = json.loads((ROOT / "data" / "pipeline" / "invent_config.json").read_text())
        r = with_retry(c.datasets.invent, rows=60, domains=cfg["domains"], dataset_prompt=cfg["dataset_prompt"],
                       training_type="instruction_dataset", idempotency_key="mif-invent-dev-v1")
        print("invent ->", r.id, "credits", r.estimated_credits, "available", r.available_credits, flush=True)
        c.datasets.wait_for_completion(r.id, timeout=3 * 3600)
        c.datasets.download(r.id, file_format="jsonl").write_to_file(seeds)
    py = str(ROOT / ".venv-tools" / "bin" / "python")
    subprocess.run([py, str(ROOT / "pipeline" / "compose.py"), str(seeds), str(D / "dev_composed.jsonl"), "0.3", "d"],
                   check=True)
    train_g = set()
    for p in ("pilot_composed.jsonl", "main_composed.jsonl"):
        for r in map(json.loads, open(ROOT / "data" / "pipeline" / p)):
            train_g |= grams(r["task"])
    for r in map(json.loads, open(ROOT / "data" / "marco" / "en.jsonl")):
        train_g |= grams(r["prompt"])
    rows = [r for r in map(json.loads, open(D / "dev_composed.jsonl")) if not grams(r["task"]) & train_g]
    print(f"dev English rows after 8-gram dedupe vs training + Marco: {len(rows)}", flush=True)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dev.csv"
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prompt", "completion"])
            w.writerows([[r["prompt"], "-"] for r in rows])
        up = c.datasets.upload_file(p, name="mif-dev-v1", processing_mode="raw",
                                    column_mapping={"prompt": "prompt", "completion": "completion"})
    c.datasets.wait_for_completion(up.dataset_id, timeout=1800)
    call = lambda **k: c.datasets.translate(up.dataset_id, sample_rate=1.0, languages=LANGS, **k)  # noqa: E731
    est = with_retry(call, estimate=True)
    print(f"translate estimate {est.estimated_credits_consumed} credits", flush=True)
    t = with_retry(call, idempotency_key="mif-translate-dev-v1")
    print("translate ->", t.dataset_id, flush=True)
    c.datasets.wait_for_completion(t.dataset_id, timeout=6 * 3600)
    c.datasets.download(t.dataset_id, file_format="jsonl").write_to_file(D / "dev_translate_raw.jsonl")
    english = {r["prompt"]: r for r in rows}
    gen = [json.loads(l) for l in open(D / "dev_translate_raw.jsonl")]
    originals = {g["translation_join_id"]: g for g in gen if g.get("target_language_code") == "original"}
    out = [dict(r, lang="en") for r in rows]
    for g in gen:
        if g.get("target_language_code") == "original":
            continue
        o = originals.get(g.get("translation_join_id")) or {}
        row = english.get(o.get("original_prompt") or o.get("prompt"))
        prompt = (g.get("enhanced_prompt") or g.get("original_prompt") or "").strip()
        if row and prompt:
            out.append({"row_id": row["row_id"], "lang": g["target_language_code"].split("-")[0].lower(),
                        "kind": row["kind"], "prompt": prompt, "instruction_id_list": row["instruction_id_list"],
                        "kwargs": row["kwargs"]})
    with open(D / "dev.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"dev set: {len(out)} prompts -> {D / 'dev.jsonl'}")


if __name__ == "__main__":
    main()
