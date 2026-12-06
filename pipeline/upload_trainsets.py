"""Upload data/train/{arm}.csv raw and print AutoScientist's derived hyperparameters (nothing is launched).

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/upload_trainsets.py
"""
import json
import sys
from pathlib import Path

from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen3.5-4B"


def main():
    suffix = sys.argv[1] if len(sys.argv) > 1 else ""  # "" (v1/v2 data) or "-v3"
    c = Adaption()
    ids = {}
    for arm in ("localize", "translate"):
        up = c.datasets.upload_file(ROOT / "data" / "train" / f"{arm}{suffix}.csv",
                                    name=f"mif-train-{arm}{suffix or '-v1'}",
                                    processing_mode="raw",
                                    column_mapping={"prompt": "prompt", "completion": "completion"})
        c.datasets.wait_for_completion(up.dataset_id, timeout=1800)
        ids[arm] = up.dataset_id
        hp = c.autoscientist.recommend_hyperparams(dataset_id=up.dataset_id, model=MODEL)
        print(arm, up.dataset_id, hp.model_dump_json(indent=1))
    (ROOT / "data" / "train" / f"dataset_ids{suffix}.json").write_text(json.dumps(ids, indent=1))


if __name__ == "__main__":
    main()
