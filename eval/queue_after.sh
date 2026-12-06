#!/bin/bash
# Evaluate trained adapters one at a time, as each becomes available (GPU is shared with new_ocr: 0.35).
# Waits on files only (no pgrep). Same command as results/qwen35-4b-base-g035.
#   AFTER=results/<previous run>/summary.json nohup eval/queue_after.sh localize-v3 translate-v3 > results/eval-queue-v3.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
wait_for() { until [ -e "$1" ]; do sleep 120; done; }
wait_for "${AFTER:-results/qwen35-4b-mif-localize/summary.json}"   # the previous eval must finish first
for ARM in "$@"; do
  M=models/qwen35-4b-mif-$ARM
  echo "=== $(date +%T) waiting for $M"
  wait_for "$M/adapter_config.json"
  echo "=== $(date +%T) eval $ARM"
  eval/run_eval.sh Qwen/Qwen3.5-4B results/qwen35-4b-mif-$ARM --lora "$M" --lora-rank 16 \
      --no-thinking --max-tokens 3072 --gpu-mem 0.35 > results/qwen35-4b-mif-$ARM.log 2>&1
  echo "exit $? $ARM"
done
notify-send "eval queue done" "$*" || true
