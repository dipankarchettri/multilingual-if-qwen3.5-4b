#!/bin/bash
# v5 chain: upload + launch pooled-v5 -> fetch adapter -> dev5 check (held-out wording) for base, pooled-v4, pooled-v5
# -> full Marco eval of pooled-v5 -> comparisons. Start detached:
#   setsid nohup pipeline/run_v5.sh > results/pipeline-v5.log 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export ADAPTION_API_KEY="$(cat ~/.adaption_key)"
step() { echo; echo "=== $(date +%T) $*"; }
step "upload + launch"
.venv-tools/bin/python pipeline/launch_v5.py || { notify-send "v5 launch failed"; exit 1; }
step "wait + fetch"
pipeline/fetch_train.sh pooled-v5
[ -e models/qwen35-4b-mif-pooled-v5/adapter_config.json ] || { notify-send "v5 fetch failed"; exit 1; }
grep -h '"status"\|"best_win_rate"\|exit' results/train-pooled-v5.log || true
step "dev5 check"
DD=data/dev5/marco_fmt OUTROOT=results/dev5 eval/dev_eval.sh base pooled-v4 pooled-v5
MARCO_DIR=data/dev5/marco_fmt .venv-tools/bin/python eval/compare.py results/dev5/base results/dev5/pooled-v4 \
    results/dev5/pooled-v5 2>/dev/null > results/compare-dev5.md || true
step "Marco eval pooled-v5"
eval/run_eval.sh Qwen/Qwen3.5-4B results/qwen35-4b-mif-pooled-v5 --lora models/qwen35-4b-mif-pooled-v5 --lora-rank 16 \
    --no-thinking --max-tokens 3072 --gpu-mem 0.35 > results/qwen35-4b-mif-pooled-v5.log 2>&1
echo "eval exit $?"
.venv-tools/bin/python eval/compare.py results/qwen35-4b-base-g035 results/qwen35-4b-mif-pooled-v4 \
    results/qwen35-4b-mif-pooled-v5 2>/dev/null > results/compare-v5.md
.venv-tools/bin/python eval/compare.py results/qwen35-4b-mif-pooled-v4 results/qwen35-4b-mif-pooled-v5 2>/dev/null \
    | grep '^\*\*' > results/compare-v5-vs-v4.md
.venv-tools/bin/python eval/analyze_failures.py results/qwen35-4b-mif-pooled-v5 2>/dev/null \
    > results/qwen35-4b-mif-pooled-v5/failures_by_instruction.txt
step "done"
notify-send "v5 chain done: see results/compare-v5.md"
