#!/bin/bash
# Check that the adapter published on Hugging Face gives the same answers as the local released adapter (v7):
# same prompts (2 files x 100), same settings, local copy vs fresh download. Deletes the download afterwards.
#   setsid nohup eval/check_hf_release.sh > results/check-hf.log 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
DL="${DL:-$ROOT/release/out/hf-download}"
ARGS=(--files sw,el --limit 100 --no-thinking --max-tokens 3072 --gpu-mem 0.35 --lora-rank 16)
fail() { echo "FAILED: $*"; notify-send "HF release check failed: $*"; rm -rf "$DL"; exit 1; }

.venv-vllm/bin/python -c "from huggingface_hub import snapshot_download as s; s('dadodido/Qwen3.5-4B-MIF-LoRA', local_dir='$DL')" || fail download
eval/run_eval.sh Qwen/Qwen3.5-4B results/check-hf/local --lora models/qwen35-4b-mif-dpo-v7 "${ARGS[@]}" || fail "local eval"
eval/run_eval.sh Qwen/Qwen3.5-4B results/check-hf/hub --lora "$DL" "${ARGS[@]}" || fail "hub eval"
.venv-tools/bin/python - <<'EOF'
import json
from pathlib import Path
for f in ("sw", "el"):
    a = {json.loads(l)["prompt"]: json.loads(l)["response"] for l in open(f"results/check-hf/local/{f}.jsonl")}
    b = {json.loads(l)["prompt"]: json.loads(l)["response"] for l in open(f"results/check-hf/hub/{f}.jsonl")}
    same = sum(a[k] == b.get(k) for k in a)
    sa = json.load(open("results/check-hf/local/summary.json"))["per_file"][f]["prompt_strict"]
    sb = json.load(open("results/check-hf/hub/summary.json"))["per_file"][f]["prompt_strict"]
    print(f"{f}: identical responses {same}/{len(a)}; prompt strict local {sa:.3f} hub {sb:.3f}")
EOF
rm -rf "$DL" && echo "deleted $DL"
notify-send "HF release check done"
echo "=== $(date +%T) done"
