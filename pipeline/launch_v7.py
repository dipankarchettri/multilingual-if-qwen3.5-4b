"""Upload the v7 preference pairs (raw) and launch one AutoScientist alignment (DPO) run warm-started from the
released v6 adapter on Hugging Face, pinned to its current commit. Hyperparameters: platform-derived (the LoRA
shape follows the warm-start adapter). Record: results/train-dpo-v7-create.json

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/launch_v7.py
"""
import json
import sys
import urllib.request
from pathlib import Path

from adaption import Adaption

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api import with_retry  # noqa: E402
from launch_train import MODEL  # noqa: E402
from launch_v4 import columns, upload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "data" / "train"
NAME, HF = "dpo-v7", "dadodido/Qwen3.5-4B-MIF-LoRA"


def main():
    out = ROOT / "results" / f"train-{NAME}-create.json"
    if out.exists():
        print("already launched")
        return
    c = Adaption()
    ids_path = T / "dataset_ids-v7.json"
    ids = json.loads(ids_path.read_text()) if ids_path.exists() else {}
    if NAME not in ids:
        ids[NAME] = upload(c, f"mif-train-{NAME}", T / f"{NAME}.csv",
                           {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"})
        ids_path.write_text(json.dumps(ids, indent=1))
    cols = columns(c, ids[NAME])
    print("columns", cols, flush=True)
    pick = lambda key: next(x for x in cols if x.endswith(key) and not x.startswith("enhanced"))  # noqa: E731
    rec = with_retry(c.autoscientist.recommend_hyperparams, dataset_id=ids[NAME], model=MODEL)
    print("recommended", rec.model_dump_json(), flush=True)
    rev = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{HF}"))["sha"]  # public repo
    run = with_retry(c.autoscientist.create, model=MODEL, dataset_id=ids[NAME], training_method="alignment",
                     column_mapping={"prompt": pick("prompt"), "chosen": pick("chosen"), "rejected": pick("rejected")},
                     warm_start={"hf_repo": HF, "revision": rev}, augmentation_domain_rows=0,
                     augmentation_general_rows=0, max_iterations=1, idempotency_key=f"mif-train-{NAME}")
    out.write_text(run.model_dump_json(indent=1))
    print(NAME, run.id, run.status, "warm start", HF, rev, flush=True)


if __name__ == "__main__":
    main()
