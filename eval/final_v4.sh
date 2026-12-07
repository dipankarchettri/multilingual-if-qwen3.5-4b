#!/bin/bash
# Full Marco eval of the dev-set winner (pooled-v4), then compare it with base and the v3 models.
#   setsid nohup eval/final_v4.sh > results/final-v4.log 2>&1 < /dev/null & disown
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
eval/run_eval.sh Qwen/Qwen3.5-4B results/qwen35-4b-mif-pooled-v4 --lora models/qwen35-4b-mif-pooled-v4 --lora-rank 16 \
    --no-thinking --max-tokens 3072 --gpu-mem 0.35 > results/qwen35-4b-mif-pooled-v4.log 2>&1
echo "eval exit $?"
.venv-tools/bin/python eval/compare.py results/qwen35-4b-base-g035 results/qwen35-4b-mif-localize-v3 \
    results/qwen35-4b-mif-translate-v3 results/qwen35-4b-mif-pooled-v4 2>/dev/null > results/compare-v4.md
.venv-tools/bin/python eval/compare.py results/qwen35-4b-mif-translate-v3 results/qwen35-4b-mif-pooled-v4 2>/dev/null \
    | grep '^\*\*' > results/compare-v4-vs-translate-v3.md
echo done
