"""Upload the pooled v4 SFT set and the DPO pairs (raw), then launch one AutoScientist run for each.

SFT v4: same pinned settings as v3 (lr 1e-4, batch 8, 3 epochs, LoRA r16, 1 iteration, no augmentation).
DPO v4: training_method "alignment" (platform runs SFT on chosen, then DPO); hyperparameters left to the
platform except LoRA r16/a32 and 1 iteration; the resolved values are saved with the run record.
Run records: results/train-pooled-v4-create.json, results/train-dpo-v4-create.json.

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/launch_v4.py
"""
import json
import sys
from pathlib import Path

from adaption import Adaption

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api import with_retry  # noqa: E402
from launch_train import MODEL, hyperparams  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "data" / "train"


def upload(c, name, path, mapping):
    up = c.datasets.upload_file(path, name=name, processing_mode="raw", column_mapping=mapping)
    c.datasets.wait_for_completion(up.dataset_id, timeout=1800)
    return up.dataset_id


def columns(c, ds):
    tmp = ROOT / "data" / "train" / f".peek-{ds}.jsonl"
    c.datasets.download(ds, file_format="jsonl").write_to_file(tmp)
    cols = list(json.loads(open(tmp).readline()).keys())
    tmp.unlink()
    return cols


def main():
    c = Adaption()
    ids_path = T / "dataset_ids-v4.json"
    ids = json.loads(ids_path.read_text()) if ids_path.exists() else {}
    if "pooled-v4" not in ids:
        ids["pooled-v4"] = upload(c, "mif-train-pooled-v4", T / "pooled-v4.csv",
                                  {"prompt": "prompt", "completion": "completion"})
    if "dpo-v4" not in ids:
        ids["dpo-v4"] = upload(c, "mif-train-dpo-v4", T / "dpo-v4.csv",
                               {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"})
    ids_path.write_text(json.dumps(ids, indent=1))
    sft_cols, dpo_cols = columns(c, ids["pooled-v4"]), columns(c, ids["dpo-v4"])
    print("columns", sft_cols, dpo_cols, flush=True)
    pick = lambda cols, key: next(x for x in cols if x.endswith(key) and not x.startswith("enhanced"))  # noqa: E731
    runs = {
        "pooled-v4": dict(dataset_id=ids["pooled-v4"], training_method="instruction", data_format="chat",
                          column_mapping={"prompt": pick(sft_cols, "prompt"), "completion": pick(sft_cols, "completion")},
                          hyperparams=hyperparams(1e-4, 8, 3)),
        "dpo-v4": dict(dataset_id=ids["dpo-v4"], training_method="alignment",
                       column_mapping={"prompt": pick(dpo_cols, "prompt"), "chosen": pick(dpo_cols, "chosen"),
                                       "rejected": pick(dpo_cols, "rejected")},
                       hyperparams={"training_type": "lora", "lora_r": 16, "lora_alpha": 32,
                                    "lora_trainable_modules": "all-linear"}),
    }
    for name, kw in runs.items():
        out = ROOT / "results" / f"train-{name}-create.json"
        if out.exists():
            print("already launched", name)
            continue
        try:  # a rejected DPO launch (e.g. too few pairs) must not stop the SFT run
            run = with_retry(c.autoscientist.create, model=MODEL, augmentation_domain_rows=0,
                             augmentation_general_rows=0, max_iterations=1, idempotency_key=f"mif-train-{name}", **kw)
        except Exception as e:
            print(f"{name} launch failed: {e}", flush=True)
            continue
        out.write_text(run.model_dump_json(indent=1))
        print(name, run.id, run.status, flush=True)


if __name__ == "__main__":
    main()
