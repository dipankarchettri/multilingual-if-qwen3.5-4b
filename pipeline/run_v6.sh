#!/bin/bash
# v6 chain: sample 4 answers per v6 prompt with the pooled-v4 adapter (GPU 0.30, shares with new_ocr) -> keep passing
# answers -> upload + train pooled-v6 -> dev5 check -> Marco eval ONLY if v6 beats v4 on dev5 (pre-registered gate).
#   setsid nohup pipeline/run_v6.sh > results/pipeline-v6.log 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export ADAPTION_API_KEY="$(cat ~/.adaption_key)"
step() { echo; echo "=== $(date +%T) $*"; }
step "sample with pooled-v4"
.venv-vllm/bin/python pipeline/distill_generate.py --prompts data/v6/prompts.jsonl --own-prompts \
    --lora models/qwen35-4b-mif-pooled-v4 --out data/v6/samples.jsonl --n 4 --gpu-mem 0.30 > results/distill-v6.log 2>&1 \
  || { notify-send "v6 sampling failed"; exit 1; }
step "select"
.venv-tools/bin/python pipeline/build_v6.py select 2>&1 | grep -v "^ERROR:absl"
step "upload + launch"
.venv-tools/bin/python pipeline/launch_v5.py pooled-v6 || { notify-send "v6 launch failed"; exit 1; }
[ -e models/qwen35-4b-mif-pooled-v6/adapter_config.json ] || pipeline/fetch_train.sh pooled-v6
[ -e models/qwen35-4b-mif-pooled-v6/adapter_config.json ] || { notify-send "v6 fetch failed"; exit 1; }
grep -h '"status"\|"best_win_rate"\|exit' results/train-pooled-v6.log || true
step "dev5 check"
DD=data/dev5/marco_fmt OUTROOT=results/dev5 eval/dev_eval.sh pooled-v6
[ -e results/dev5/pooled-v6/summary.json ] || { notify-send "v6 dev eval failed"; echo "dev eval failed"; exit 1; }
MARCO_DIR=data/dev5/marco_fmt .venv-tools/bin/python eval/compare.py results/dev5/base results/dev5/pooled-v4 \
    results/dev5/pooled-v6 2>/dev/null > results/compare-dev5-v6.md
MARCO_DIR=data/dev5/marco_fmt .venv-tools/bin/python eval/compare.py results/dev5/pooled-v4 results/dev5/pooled-v6 \
    2>/dev/null | grep '^\*\*' | tee results/compare-dev5-v6-vs-v4.md
D=$(grep '^\*\*all primary' results/compare-dev5-v6-vs-v4.md | sed -E 's/.*delta ([-+][0-9.]+).*/\1/')
if awk -v d="$D" 'BEGIN{exit !(d > 0)}'; then
  step "dev gate passed (v6 - v4 = $D): Marco eval pooled-v6"
  eval/run_eval.sh Qwen/Qwen3.5-4B results/qwen35-4b-mif-pooled-v6 --lora models/qwen35-4b-mif-pooled-v6 --lora-rank 16 \
      --no-thinking --max-tokens 3072 --gpu-mem 0.35 > results/qwen35-4b-mif-pooled-v6.log 2>&1
  echo "eval exit $?"
  .venv-tools/bin/python eval/compare.py results/qwen35-4b-base-g035 results/qwen35-4b-mif-pooled-v4 \
      results/qwen35-4b-mif-pooled-v6 2>/dev/null > results/compare-v6.md
  .venv-tools/bin/python eval/compare.py results/qwen35-4b-mif-pooled-v4 results/qwen35-4b-mif-pooled-v6 2>/dev/null \
      | grep '^\*\*' > results/compare-v6-vs-v4.md
  .venv-tools/bin/python eval/analyze_failures.py results/qwen35-4b-mif-pooled-v6 2>/dev/null \
      > results/qwen35-4b-mif-pooled-v6/failures_by_instruction.txt
  notify-send "v6 chain done: see results/compare-v6.md"
else
  step "dev gate failed (v6 - v4 = $D): no Marco eval, pooled-v4 ships"
  notify-send "v6 failed the dev gate; pooled-v4 ships"
fi
step "done"
