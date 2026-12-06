#!/bin/bash
# v3 overnight chain: base-model samples -> select -> upload -> train both arms (3 epochs, as v2) -> fetch -> eval
# after the v1/v2 queue. Pre-registered: same hyperparameters as v2 (chosen before any v2 Marco result).
#   nohup pipeline/run_v3.sh > results/pipeline-v3.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export ADAPTION_API_KEY="$(cat ~/.adaption_key)"
step() { echo; echo "=== $(date +%T) $*"; }
step "sample base-model answers"
.venv-vllm/bin/python pipeline/distill_generate.py --n 4 --gpu-mem 0.30
step "select"
.venv-tools/bin/python pipeline/distill_select.py
step "upload v3 sets"
.venv-tools/bin/python pipeline/upload_trainsets.py -v3
step "train v3"
for ARM in localize translate; do
  .venv-tools/bin/python pipeline/launch_train.py $ARM --lr 1e-4 --batch 8 --epochs 3 --tag v3 --ids dataset_ids-v3.json
done
pipeline/fetch_train.sh localize-v3 & pipeline/fetch_train.sh translate-v3 & wait
grep -h '"best_win_rate"\|exit' results/train-localize-v3.log results/train-translate-v3.log || true
step "eval v3 (after the v1/v2 queue)"
AFTER=results/qwen35-4b-mif-translate-v2/summary.json eval/queue_after.sh localize-v3 translate-v3
step "done"
notify-send "v3 chain done" || true
