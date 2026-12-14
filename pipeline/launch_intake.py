"""Upload data/train/intake-v1.csv (raw) and launch one AutoScientist SFT run warm-started from the released MIF
adapter on Hugging Face, pinned to its current commit. LoRA keys are omitted: a warm start must use the adapter's own shape.
Record: results/train-intake-v1-create.json

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/launch_intake.py
"""
import json
import sys
import urllib.request
from pathlib import Path

from adaption import Adaption

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api import with_retry  # noqa: E402
from launch_train import MODEL, hyperparams  # noqa: E402
from launch_v4 import columns, upload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "data" / "train"
NAME, HF = "intake-v1", "dadodido/Qwen3.5-4B-MIF-LoRA"


def main():
    out = ROOT / "results" / f"train-{NAME}-create.json"
    if out.exists():
        print("already launched")
        return
    c = Adaption()
    ids_path = T / "dataset_ids-intake.json"
    ids = json.loads(ids_path.read_text()) if ids_path.exists() else {}
    if NAME not in ids:
        ids[NAME] = upload(c, f"mif-train-{NAME}", T / f"{NAME}.csv", {"prompt": "prompt", "completion": "completion"})
        ids_path.write_text(json.dumps(ids, indent=1))
    cols = columns(c, ids[NAME])
    pick = lambda key: next(x for x in cols if x.endswith(key) and not x.startswith("enhanced"))  # noqa: E731
    rev = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{HF}"))["sha"]
    run = with_retry(c.autoscientist.create, model=MODEL, dataset_id=ids[NAME], training_method="instruction",
                     data_format="chat", column_mapping={"prompt": pick("prompt"), "completion": pick("completion")},
                     hyperparams={k: v for k, v in hyperparams(1e-4, 8, 2).items() if not k.startswith("lora_")},  # warm start keeps the adapter's LoRA shape
                     warm_start={"hf_repo": HF, "revision": rev},
                     augmentation_domain_rows=0, augmentation_general_rows=0, max_iterations=1,
                     idempotency_key=f"mif-train-{NAME}")
    out.write_text(run.model_dump_json(indent=1))
    print(NAME, run.id, run.status, "warm start", HF, rev, flush=True)


if __name__ == "__main__":
    main()
