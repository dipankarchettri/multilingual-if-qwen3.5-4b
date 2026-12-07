#!/bin/bash
# v4 chain: wait for v3-model samples of hard prompts -> check -> build pooled SFT + DPO -> upload + launch ->
# fetch adapters -> dev-set eval of all candidates. Start detached:
#   setsid nohup pipeline/run_v4.sh > results/pipeline-v4.log 2>&1 < /dev/null & disown
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export ADAPTION_API_KEY="$(cat ~/.adaption_key)"
step() { echo; echo "=== $(date +%T) $*"; }
step "wait for v3 samples of hard prompts"
until grep -q "^wrote " results/distill-v3hard.log; do
  grep -q Traceback results/distill-v3hard.log && { echo "generation failed"; exit 1; }; sleep 120; done
step "check samples"
.venv-tools/bin/python pipeline/check_samples.py data/distill/samples_v3hard.jsonl data/distill/checks_v3hard.jsonl 2>/dev/null
step "build v4 SFT + DPO"
.venv-tools/bin/python pipeline/build_v4.py
step "upload + launch"
.venv-tools/bin/python pipeline/launch_v4.py
pipeline/fetch_train.sh pooled-v4 & pipeline/fetch_train.sh dpo-v4 & wait
grep -h '"status"\|"best_win_rate"\|exit' results/train-pooled-v4.log results/train-dpo-v4.log || true
step "wait for dev set"
until [ -e data/dev/dev.jsonl ]; do sleep 120; done
[ -d data/dev/marco_fmt ] || .venv-tools/bin/python pipeline/dev_to_marco.py
step "dev eval"
CANDS="base localize-v3 translate-v3"
for m in pooled-v4 dpo-v4; do [ -e models/qwen35-4b-mif-$m/adapter_config.json ] && CANDS="$CANDS $m"; done
eval/dev_eval.sh $CANDS
step "done"
