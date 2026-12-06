#!/bin/bash
# Generate + score Marco-Bench-MIF for one model (optionally with a LoRA), then notify.
# Usage:
#   eval/run_eval.sh <model> <out_dir> [extra generate.py args...]
# Examples:
#   eval/run_eval.sh Qwen/Qwen3.5-4B results/qwen35-4b-base --no-thinking
#   eval/run_eval.sh Qwen/Qwen3.5-4B results/runA --lora adapters/runA --lora-rank 16 --no-thinking
#   eval/run_eval.sh Qwen/Qwen3-0.6B results/smoke --files en,sw,th,zh_local --limit 20 --no-thinking
# Run in background for full evals:  nohup eval/run_eval.sh ... > results/<name>.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VLLM_PY="${VLLM_PY:-$ROOT/.venv-vllm/bin/python}"   # vLLM 0.19.1 (Qwen3.5 support, torch cu128)
TOOLS_PY="$ROOT/.venv-tools/bin/python"
MODEL="$1"; OUT="$2"; shift 2
cd "$ROOT"
export HF_HUB_ENABLE_HF_TRANSFER=0   # hf_transfer is not installed in the vllm env
if "$VLLM_PY" eval/generate.py --model "$MODEL" --out "$OUT" "$@" && "$TOOLS_PY" eval/score.py "$OUT"; then
  MSG=$("$TOOLS_PY" -c "import json,sys;a=json.load(open(sys.argv[1]))['aggregate']['avg_excl_en'];print('avg excl. en prompt_strict = %.3f' % a['prompt_strict'] if a else 'scored')" "$OUT/summary.json")
  notify-send "Marco eval done" "$OUT: $MSG" || true   # no notification daemon is not a failure
else
  notify-send "Marco eval FAILED" "$OUT (see log)" || true; exit 1
fi
