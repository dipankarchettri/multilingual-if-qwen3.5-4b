"""Stage and upload the structured-intake release: adapter (model repo) and data (dataset repo).

  .venv-vllm/bin/python release/build_intake_hf.py stage             -> release/out-intake/{model,dataset}
  .venv-vllm/bin/python release/build_intake_hf.py upload [--public]
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_hf import GITHUB, GITHUB_URL, KEEP, MODEL as MIF_MODEL, fill  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "release" / "out-intake"
MODEL, DATASET = "dadodido/Qwen3.5-4B-Intake-LoRA", "dadodido/structured-intake-multilingual"
ADAPTER = ROOT / "models" / "qwen35-4b-mif-intake-v1"
D = ROOT / "data" / "intake"


def table():
    rows = [l for l in (ROOT / "results" / "compare-intake.md").read_text().splitlines() if l.startswith("|")]
    return "\n".join(rows)


def stats():
    lines = (ROOT / "results" / "compare-intake.md").read_text().splitlines()
    return "\n".join(f"- {l.strip('*').replace('**', '')}" for l in lines if l.startswith("**yo"))


def dev5():
    return "\n".join(f"- {l.replace('**', '').replace(': base ', ': v7 ')}" for l in
                     (ROOT / "results" / "compare-dev5-intake-vs-dpo-v7.md").read_text().splitlines() if l.strip())


def stage():
    if OUT.exists():
        shutil.rmtree(OUT)
    m, ds = OUT / "model", OUT / "dataset" / "data"
    m.mkdir(parents=True)
    ds.mkdir(parents=True)
    for f in KEEP:
        shutil.copy(ADAPTER / f, m / f)
    cfg = json.loads((ADAPTER / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-4B"
    (m / "adapter_config.json").write_text(json.dumps(cfg, indent=2))

    msgs = {r["id"]: r for r in map(json.loads, open(D / "messages.jsonl"))}
    n = {"train": 0, "test": 0}
    with open(ds / "train.jsonl", "w") as f:
        for r in map(json.loads, open(ROOT / "data" / "train" / "intake-v1.jsonl")):
            if r["source"] != "intake":
                continue
            src = msgs[r["row_id"]]
            f.write(json.dumps({"id": r["row_id"], "lang": r["lang"], "schema": r["schema"], "message": src["message"],
                                "message_en": src["message_en"], "prompt": r["prompt"], "completion": r["completion"]},
                               ensure_ascii=False) + "\n")
            n["train"] += 1
    gold = json.loads((D / "test_gold.json").read_text())
    with open(ds / "test.jsonl", "w") as f:
        for p in sorted((D / "test_fmt").glob("*.jsonl")):
            for x in map(json.loads, open(p)):
                g = gold[str(x["key"])]
                src = msgs[g["id"]]
                f.write(json.dumps({"id": g["id"], "lang": g["lang"], "schema": g["schema"],
                                    "held_out_schema": g["schema"] == "transport_request", "message": src["message"],
                                    "message_en": src["message_en"], "prompt": x["prompt"],
                                    "label": json.dumps(g["label"], ensure_ascii=False)}, ensure_ascii=False) + "\n")
                n["test"] += 1
    kv = dict(MODEL=MODEL, DATASET=DATASET, MIF_MODEL=MIF_MODEL, MIF_MODEL_URL=f"https://huggingface.co/{MIF_MODEL}", GITHUB=GITHUB, GITHUB_URL=GITHUB_URL,
              N_TRAIN=f"{n['train']:,}", N_TEST=f"{n['test']:,}", TABLE=table(), STATS=stats(), DEV5=dev5())
    (m / "README.md").write_text(fill((ROOT / "release" / "intake_model_card.md").read_text(), **kv))
    (OUT / "dataset" / "README.md").write_text(fill((ROOT / "release" / "intake_dataset_card.md").read_text(), **kv))
    print("staged", n)


def upload(public):
    from huggingface_hub import HfApi
    api = HfApi()
    for repo, kind, folder in ((MODEL, "model", OUT / "model"), (DATASET, "dataset", OUT / "dataset")):
        api.create_repo(repo, repo_type=kind, private=not public, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type=kind, folder_path=folder, commit_message="Release")
        print("uploaded", kind, f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}", flush=True)


if __name__ == "__main__":
    stage() if sys.argv[1] == "stage" else upload("--public" in sys.argv)
