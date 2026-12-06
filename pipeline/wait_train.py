"""Wait for an AutoScientist run, save its final record, and download the adapter archive.

  ADAPTION_API_KEY="$(cat ~/.adaption_key)" .venv-tools/bin/python pipeline/wait_train.py localize
"""
import json
import sys
from pathlib import Path

from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent


def main():
    arm = sys.argv[1]  # e.g. localize or localize-v2
    run_id = json.loads((ROOT / "results" / f"train-{arm}-create.json").read_text())["id"]
    c = Adaption()
    run = c.autoscientist.wait_for_completion(run_id, max_interval=300, timeout=24 * 3600)
    (ROOT / "results" / f"train-{arm}-final.json").write_text(run.model_dump_json(indent=1))
    print(run.model_dump_json(indent=1))
    if run.status == "succeeded":
        out = ROOT / "models" / f"qwen35-4b-mif-{arm}.tar.zst"  # the archive is zstd, not gzip
        out.parent.mkdir(exist_ok=True)
        c.autoscientist.download(run_id).write_to_file(out)
        print("downloaded", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
