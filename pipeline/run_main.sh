#!/bin/bash
# Main data run: seeds (already launched) -> compose -> English completions -> verify -> merge with pilot
# -> decontaminate -> Localize arm -> Translate arm -> re-verify. Each step logs to stdout.
#   nohup pipeline/run_main.sh > results/pipeline-main.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
PY=.venv-tools/bin/python
D=data/pipeline
LANGS=sw,yo,kk,bn,ur,ko,ja,pl,tr,el,uk,ar
export ADAPTION_API_KEY="$(cat ~/.adaption_key)"
step() { echo; echo "=== $(date +%T) $*"; }

step "wait for invent and download seeds"
$PY - <<'EOF'
from adaption import Adaption
c = Adaption(); ds = open('data/pipeline/main_invent_id.txt').read().strip()
c.datasets.wait_for_completion(ds, timeout=3 * 3600)
c.datasets.download(ds, file_format='jsonl').write_to_file('data/pipeline/main_seeds.jsonl')
print(sum(1 for _ in open('data/pipeline/main_seeds.jsonl')), 'seeds')
EOF

step "compose"
$PY pipeline/compose.py $D/main_seeds.jsonl $D/main_composed.jsonl 0.3 m

step "English completions (Adaptive Data)"
$PY pipeline/adapt_completions.py $D/main_composed.jsonl $D/main_completions.jsonl --key main-v1

step "verify English"
$PY pipeline/verify_english.py $D/main_composed.jsonl $D/main_completions.jsonl $D/main_verified.jsonl

step "merge with pilot and decontaminate"
cat $D/pilot_verified.jsonl $D/main_verified.jsonl > $D/all_verified_raw.jsonl
$PY pipeline/decontam.py $D/all_verified_raw.jsonl $D/all_verified.jsonl

for ARM in localize translate; do
  step "$ARM arm: $LANGS"
  $PY pipeline/expand_languages.py $ARM $D/all_verified.jsonl $D/main_$ARM.jsonl --langs $LANGS --key main-v1
  $PY pipeline/verify_translated.py $ARM $D/all_verified.jsonl $D/main_$ARM.jsonl $D/main_${ARM}_verified.jsonl
done

step "done"
notify-send "MIF data pipeline done" "see results/pipeline-main.log" || true
