#!/bin/bash
# Intake chain after the data is built: launch training (API) -> wait + fetch -> pause OCR -> intake test set for base,
# the released MIF adapter and the intake adapter, plus dev5 for the intake adapter -> restart OCR (on any exit, verified)
# -> score (CPU). Rule pre-registered in pipeline/build_intake.py.
#   MIF=<released adapter dir name under models/> setsid nohup pipeline/run_intake_gpu.sh > results/pipeline-intake-gpu.log 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export ADAPTION_API_KEY="$(cat ~/.adaption_key)"
step() { echo; echo "=== $(date '+%F %T') $*"; }
MIF=${MIF:?set MIF to the released adapter name, e.g. pooled-v6 or dpo-v7}
M=models/qwen35-4b-mif-intake-v1
TD=data/intake/test_fmt; OUT=results/intake
OCR_STOPPED=0

restart_ocr() {
  [ "$OCR_STOPPED" = 1 ] || return 0
  step "kannada-ocr start"; kannada-ocr start
  for i in $(seq 1 60); do
    S=$(kannada-ocr status 2>&1)  # capture first: grep -q on a pipe + pipefail reports failure on SIGPIPE
    if grep -q "server on port 8100: answering" <<< "$S" && grep -q "^corpus: running" <<< "$S"; then
      step "OCR verified running"; kannada-ocr status 2>&1 | head -6; notify-send "kannada-ocr restarted and verified running"
      OCR_STOPPED=0; return 0
    fi
    sleep 20
  done
  step "OCR NOT verified after 20 min"; kannada-ocr status 2>&1 | head -8
  notify-send -u critical "kannada-ocr did NOT come back: run 'kannada-ocr status'"
}
trap restart_ocr EXIT

step "launch"
.venv-tools/bin/python pipeline/launch_intake.py || { notify-send "intake launch failed"; exit 1; }
step "wait + fetch"
[ -e $M/adapter_config.json ] || pipeline/fetch_train.sh intake-v1
[ -e $M/adapter_config.json ] || { notify-send "intake fetch failed"; exit 1; }
grep -h '"status"\|"best_win_rate"' results/train-intake-v1.log || true

step "wait until no other GPU job of ours runs, then pause OCR"
while pgrep -f "run_v7_gpu.sh|eval/generate.py" > /dev/null; do sleep 60; done
S=$(kannada-ocr status 2>&1); if grep -q "^vllm: running" <<< "$S"; then kannada-ocr stop; OCR_STOPPED=1; fi
for i in $(seq 1 30); do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 18000 ] && break; sleep 10
done
echo "free GPU MiB: $FREE"; [ "$FREE" -ge 18000 ] || { notify-send "intake: GPU not free"; exit 1; }

ARGS=(--data-dir $TD --no-thinking --max-tokens 1024 --gpu-mem 0.35)
step "intake test: base"
[ -e $OUT/base/meta.json ] || .venv-vllm/bin/python eval/generate.py --model Qwen/Qwen3.5-4B --out $OUT/base "${ARGS[@]}" > $OUT-base.log 2>&1
step "intake test: $MIF"
[ -e $OUT/$MIF/meta.json ] || .venv-vllm/bin/python eval/generate.py --model Qwen/Qwen3.5-4B --out $OUT/$MIF --lora models/qwen35-4b-mif-$MIF --lora-rank 16 "${ARGS[@]}" > $OUT-$MIF.log 2>&1
step "intake test: intake-v1"
[ -e $OUT/intake-v1/meta.json ] || .venv-vllm/bin/python eval/generate.py --model Qwen/Qwen3.5-4B --out $OUT/intake-v1 --lora $M --lora-rank 16 "${ARGS[@]}" > $OUT-intake-v1.log 2>&1
step "dev5: intake-v1 (instruction following kept?)"
DD=data/dev5/marco_fmt OUTROOT=results/dev5 eval/dev_eval.sh intake-v1
restart_ocr

step "score"
.venv-tools/bin/python pipeline/build_intake.py score $OUT/base $OUT/$MIF $OUT/intake-v1 | tee results/compare-intake.md
MARCO_DIR=data/dev5/marco_fmt .venv-tools/bin/python eval/compare.py results/dev5/$MIF results/dev5/intake-v1 2>/dev/null \
    | grep '^\*\*' | tee results/compare-dev5-intake-vs-$MIF.md
notify-send "intake chain done: results/compare-intake.md"
step "done"
