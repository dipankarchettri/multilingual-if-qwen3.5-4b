#!/bin/bash
# Score candidates on the private dev set (data/dev/marco_fmt): same generation settings as the Marco evals.
#   eval/dev_eval.sh base localize-v3 translate-v3 v4 ...   ("base" = no adapter; others = models/qwen35-4b-mif-<name>)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
DD=data/dev/marco_fmt
for M in "$@"; do
  OUT=results/dev/$M; LORA=()
  [ "$M" != base ] && LORA=(--lora models/qwen35-4b-mif-$M --lora-rank 16)
  [ -e $OUT/summary.json ] && { echo "skip $M (done)"; continue; }
  .venv-vllm/bin/python eval/generate.py --model Qwen/Qwen3.5-4B --data-dir $DD --out $OUT "${LORA[@]}" \
      --no-thinking --max-tokens 3072 --gpu-mem 0.35 > results/dev-$M.log 2>&1 \
    && .venv-tools/bin/python eval/score.py $OUT --data-dir $DD 2>/dev/null | tail -1
  echo "exit $? $M"
done
