"""Write data/dev/dev.jsonl as Marco-format files (data/dev/marco_fmt/<lang>.jsonl) so eval/generate.py and
eval/score.py run on it unchanged (--data-dir data/dev/marco_fmt)."""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "data" / "dev" / "marco_fmt"
out.mkdir(parents=True, exist_ok=True)
by = collections.defaultdict(list)
for i, r in enumerate(map(json.loads, open(ROOT / "data" / "dev" / "dev.jsonl"))):
    by[r["lang"]].append({"key": i, "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"],
                          "kwargs": r["kwargs"]})
for lang, rows in by.items():
    with open(out / f"{lang}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print({k: len(v) for k, v in sorted(by.items())})
