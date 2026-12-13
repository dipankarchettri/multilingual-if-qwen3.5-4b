#!/bin/bash
# v7 chain (rule pre-registered in pipeline/build_v7.py).
#   train: upload pairs + launch DPO warm-started from v6 + wait + fetch (no GPU)
#   gpu:   dev5 check vs pooled-v6 -> Marco eval only if v7 wins dev5 (needs ~17 GB GPU: pause OCR first)
#   setsid nohup pipeline/run_v7.sh train > results/pipeline-v7-train.log 2>&1 < /dev/null & disown
#   setsid nohup pipeline/run_v7.sh gpu   > results/pipeline-v7-gpu.log   2>&1 < /dev/null & disown
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export ADAPTION_API_KEY="$(cat ~/.adaption_key)"
step() { echo; echo "=== $(date +%T) $*"; }
M=models/qwen35-4b-mif-dpo-v7

if [ "$1" = train ]; then
  step "upload + launch"
  .venv-tools/bin/python pipeline/launch_v7.py || { notify-send "v7 launch failed"; exit 1; }
  step "wait + fetch"
  [ -e $M/adapter_config.json ] || pipeline/fetch_train.sh dpo-v7
  [ -e $M/adapter_config.json ] || { notify-send "v7 fetch failed"; exit 1; }
  grep -h '"status"\|"best_win_rate"\|exit' results/train-dpo-v7.log || true
  grep -h '"r"\|lora_alpha\|base_model_name' $M/adapter_config.json
  notify-send "v7 trained and fetched: pause OCR, then run the gpu stage"
  step "done"
  exit 0
fi

step "dev5 check"
DD=data/dev5/marco_fmt OUTROOT=results/dev5 eval/dev_eval.sh dpo-v7
[ -e results/dev5/dpo-v7/summary.json ] || { notify-send "v7 dev eval failed"; echo "dev eval failed"; exit 1; }
MARCO_DIR=data/dev5/marco_fmt .venv-tools/bin/python eval/compare.py results/dev5/pooled-v6 results/dev5/dpo-v7 \
    2>/dev/null | grep '^\*\*' | tee results/compare-dev5-v7-vs-v6.md
D=$(grep '^\*\*all primary' results/compare-dev5-v7-vs-v6.md | sed -E 's/.*delta ([-+][0-9.]+).*/\1/')
if awk -v d="$D" 'BEGIN{exit !(d > 0)}'; then
  step "dev gate passed (v7 - v6 = $D): Marco eval dpo-v7"
  eval/run_eval.sh Qwen/Qwen3.5-4B results/qwen35-4b-mif-dpo-v7 --lora $M --lora-rank 16 \
      --no-thinking --max-tokens 3072 --gpu-mem 0.35 > results/qwen35-4b-mif-dpo-v7.log 2>&1
  echo "eval exit $?"
  .venv-tools/bin/python eval/compare.py results/qwen35-4b-base-g035 results/qwen35-4b-mif-pooled-v6 \
      results/qwen35-4b-mif-dpo-v7 2>/dev/null > results/compare-v7.md
  .venv-tools/bin/python eval/compare.py results/qwen35-4b-mif-pooled-v6 results/qwen35-4b-mif-dpo-v7 2>/dev/null \
      | grep '^\*\*' > results/compare-v7-vs-v6.md
  .venv-tools/bin/python eval/analyze_failures.py results/qwen35-4b-mif-dpo-v7 2>/dev/null \
      > results/qwen35-4b-mif-dpo-v7/failures_by_instruction.txt
  notify-send "v7 chain done: see results/compare-v7-vs-v6.md"
else
  step "dev gate failed (v7 - v6 = $D): no Marco eval, pooled-v6 stays"
  notify-send "v7 failed the dev gate; pooled-v6 stays"
fi
step "done"
