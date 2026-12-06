#!/bin/bash
# Wait for the last eval (translate-v3), then write results/compare-all.md:
#   (1) every run vs base-g035, per file, with paired-bootstrap CIs (trained / held-out / all)
#   (2) Localize vs Translate within each version (translate minus localize)
#   (3) localized-minus-MT test-file gaps per run (ar, es, ms, yo)
#   (4) v3 training-data source mix
#   nohup eval/report_all.sh > results/report-all.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
PY=.venv-tools/bin/python; R=results; OUT=$R/compare-all.md
until [ -e $R/qwen35-4b-mif-translate-v3/summary.json ] || grep -q "^exit [1-9]" $R/pipeline-v3.log 2>/dev/null; do sleep 300; done
RUNS=$(for v in localize translate localize-v2 translate-v2 localize-v3 translate-v3; do
         [ -e $R/qwen35-4b-mif-$v/summary.json ] && echo $R/qwen35-4b-mif-$v; done)
{
  echo "# Marco-Bench-MIF results ($(date '+%F %H:%M'))"; echo
  echo "Base: qwen35-4b-base-g035 (same command: --gpu-mem 0.35 --no-thinking --max-tokens 3072). Prompt-level strict accuracy. d = run minus base."; echo
  echo "## 1. Every run vs base"; echo
  $PY eval/compare.py $R/qwen35-4b-base-g035 $RUNS 2>/dev/null; echo
  echo "## 2. Localize vs Translate within each version (d = translate minus localize)"; echo
  for v in "" -v2 -v3; do
    if [ -e $R/qwen35-4b-mif-localize$v/summary.json ] && [ -e $R/qwen35-4b-mif-translate$v/summary.json ]; then
      echo "### version ${v:-v1}"; echo
      $PY eval/compare.py $R/qwen35-4b-mif-localize$v $R/qwen35-4b-mif-translate$v 2>/dev/null | grep '^\*\*'; echo
    fi
  done
  echo "## 3. English and localized-minus-MT test files"; echo
  for d in $R/qwen35-4b-base-g035 $RUNS; do
    $PY -c "import json,sys;a=json.load(open(sys.argv[1]+'/summary.json'))['aggregate'];print('- %s: en %.3f, loops (avg) %.3f, local-mt %s'%(sys.argv[1].split('/')[-1],a['en']['prompt_strict'],a['avg_excl_en']['looped'],a['local_minus_mt_prompt_strict']))" $d
  done; echo
  echo "## 4. v3 training data source mix"; echo; echo '```'
  grep -E "base-sample share|base sample used" $R/pipeline-v3.log; echo '```'
} > $OUT
echo "wrote $OUT"
notify-send "All results ready" "$OUT" || true
