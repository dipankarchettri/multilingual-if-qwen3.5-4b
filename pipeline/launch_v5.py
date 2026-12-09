"""Upload pooled-v5 or another pooled set (argv[1], e.g. pooled-v6) (raw) and launch one AutoScientist SFT run with the v3/v4 settings
(lr 1e-4, batch 8, 3 epochs, LoRA r16/a32, 1 iteration, no augmentation). Record: results/train-pooled-v5-create.json

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/launch_v5.py
"""
import json
import sys
from pathlib import Path

from adaption import Adaption

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api import with_retry  # noqa: E402
from launch_train import MODEL, hyperparams  # noqa: E402
from launch_v4 import columns, upload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "data" / "train"


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "pooled-v5"
    c = Adaption()
    ids_path = T / f"dataset_ids-{name.split('-')[-1]}.json"
    ids = json.loads(ids_path.read_text()) if ids_path.exists() else {}
    if name not in ids:
        ids[name] = upload(c, f"mif-train-{name}", T / f"{name}.csv",
                                  {"prompt": "prompt", "completion": "completion"})
        ids_path.write_text(json.dumps(ids, indent=1))
    cols = columns(c, ids[name])
    pick = lambda key: next(x for x in cols if x.endswith(key) and not x.startswith("enhanced"))  # noqa: E731
    out = ROOT / "results" / f"train-{name}-create.json"
    if out.exists():
        print("already launched")
        return
    run = with_retry(c.autoscientist.create, model=MODEL, dataset_id=ids[name], training_method="instruction",
                     data_format="chat", column_mapping={"prompt": pick("prompt"), "completion": pick("completion")},
                     hyperparams=hyperparams(1e-4, 8, 3), augmentation_domain_rows=0, augmentation_general_rows=0,
                     max_iterations=1, idempotency_key=f"mif-train-{name}")
    out.write_text(run.model_dump_json(indent=1))
    print(name, run.id, run.status, flush=True)


if __name__ == "__main__":
    main()
