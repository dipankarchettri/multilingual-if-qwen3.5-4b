#!/bin/bash
# v7 GPU stage with OCR hand-off (the user's kannada-ocr job shares the GPU):
#   wait for the v7 adapter -> kannada-ocr stop -> dev5 gate -> Marco eval if v7 wins dev5 -> kannada-ocr start
#   -> verify OCR is serving again. OCR is restarted on ANY exit once it was stopped (trap), and verified.
#   setsid nohup pipeline/run_v7_gpu.sh > results/pipeline-v7-gpu.log 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
step() { echo; echo "=== $(date '+%F %T') $*"; }
M=models/qwen35-4b-mif-dpo-v7
OCR_STOPPED=0

restart_ocr() {
  [ "$OCR_STOPPED" = 1 ] || return 0
  step "kannada-ocr start"
  kannada-ocr start
  for i in $(seq 1 60); do  # vLLM load takes a few minutes; poll up to 20 min
    if kannada-ocr status 2>&1 | grep -q "server on port 8100: answering" \
       && kannada-ocr status 2>&1 | grep -q "^corpus: running"; then
      step "OCR verified running"; kannada-ocr status 2>&1 | head -6
      notify-send "kannada-ocr restarted and verified running"
      OCR_STOPPED=0; return 0
    fi
    sleep 20
  done
  step "OCR NOT verified after 20 min"; kannada-ocr status 2>&1 | head -8
  notify-send -u critical "kannada-ocr did NOT come back: run 'kannada-ocr status'"
}
trap restart_ocr EXIT

step "wait for the v7 adapter"
until [ -e $M/adapter_config.json ]; do
  if ! pgrep -f "run_v7.sh train" > /dev/null; then
    sleep 30; [ -e $M/adapter_config.json ] && break
    echo "v7 training chain ended without an adapter; OCR untouched"; notify-send "v7 training/fetch failed"; exit 1
  fi
  sleep 60
done
grep -h '"r"\|lora_alpha' $M/adapter_config.json

step "kannada-ocr stop"
kannada-ocr stop
OCR_STOPPED=1
for i in $(seq 1 30); do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$FREE" -ge 18000 ] && break
  sleep 10
done
echo "free GPU MiB: $FREE"
[ "$FREE" -ge 18000 ] || { notify-send "v7: GPU not free after OCR stop"; echo "GPU not free"; exit 1; }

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
  restart_ocr   # GPU work done; scoring below is CPU only
  .venv-tools/bin/python eval/compare.py results/qwen35-4b-base-g035 results/qwen35-4b-mif-pooled-v6 \
      results/qwen35-4b-mif-dpo-v7 2>/dev/null > results/compare-v7.md
  .venv-tools/bin/python eval/compare.py results/qwen35-4b-mif-pooled-v6 results/qwen35-4b-mif-dpo-v7 2>/dev/null \
      | grep '^\*\*' | tee results/compare-v7-vs-v6.md
  .venv-tools/bin/python eval/analyze_failures.py results/qwen35-4b-mif-dpo-v7 2>/dev/null \
      > results/qwen35-4b-mif-dpo-v7/failures_by_instruction.txt
  .venv-tools/bin/python - <<'EOF' | tee results/v7-short-answers.md
import json
for run in ("qwen35-4b-base-g035", "qwen35-4b-mif-pooled-v6", "qwen35-4b-mif-dpo-v7"):
    files = json.load(open(f"results/{run}/summary.json"))["aggregate"]["primary_files"]
    s = json.load(open(f"results/{run}/summary.json"))
    short = [sum(len(json.loads(l)["response"]) < 200 for l in open(f"results/{run}/{f}.jsonl")) /
             sum(1 for _ in open(f"results/{run}/{f}.jsonl")) for f in files]
    print(f"{run}: answers under 200 chars {sum(short) / len(short):.4f}; looped {s['aggregate']['avg_excl_en']['looped']:.4f}; "
          f"en prompt_strict {s['per_file']['en']['prompt_strict']:.4f}")
EOF
  notify-send "v7 chain done: see results/compare-v7-vs-v6.md"
else
  step "dev gate failed (v7 - v6 = $D): no Marco eval, pooled-v6 stays"
  notify-send "v7 failed the dev gate; pooled-v6 stays"
fi
step "done"
