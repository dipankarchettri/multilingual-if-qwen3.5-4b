"""Launch ONE AutoScientist training run for one arm, every setting pinned so the arms are comparable.

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/launch_train.py localize --lr 1e-4 --batch 16

max_iterations=1 (the default loop of 3 picks a checkpoint by its own win rate, which would break the A/B),
no augmentation, raw chat format. The create response is saved to results/train-{arm}-create.json.
"""
import argparse
import json
from pathlib import Path

from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen3.5-4B"


def hyperparams(lr, batch, epochs):
    return {"training_type": "lora", "n_epochs": epochs, "learning_rate": lr, "batch_size": batch,
            "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "lora_trainable_modules": "all-linear",
            "lr_scheduler_type": "cosine", "min_lr_ratio": 0.1, "scheduler_num_cycles": 0.5,
            "warmup_ratio": 0.03, "max_grad_norm": 1.0, "weight_decay": 0.0, "train_on_inputs": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["localize", "translate"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--batch", required=True, help="int or 'max'")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--ids", default="dataset_ids.json", help="file in data/train with the dataset id per arm")
    ap.add_argument("--tag", default="v1", help="version tag: idempotency key and output file names")
    a = ap.parse_args()
    batch = a.batch if a.batch == "max" else int(a.batch)
    ds = json.loads((ROOT / "data" / "train" / a.ids).read_text())[a.arm]
    c = Adaption()
    run = c.autoscientist.create(
        dataset_id=ds, model=MODEL, training_method="instruction", data_format="chat",
        column_mapping={"prompt": "original_prompt", "completion": "original_completion"},  # raw ingest renames columns
        hyperparams=hyperparams(a.lr, batch, a.epochs), augmentation_domain_rows=0, augmentation_general_rows=0,
        max_iterations=1, idempotency_key=f"mif-train-{a.arm}-{a.tag}")
    out = ROOT / "results" / f"train-{a.arm}{'' if a.tag == 'v1' else '-' + a.tag}-create.json"
    out.write_text(run.model_dump_json(indent=1))
    print(run.model_dump_json(indent=1))


if __name__ == "__main__":
    main()
