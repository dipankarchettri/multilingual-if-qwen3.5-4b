#!/bin/bash
# Intake data chain (API only, no GPU): English messages (Adaptive Data adapt) -> Translate (yo, sw, kk, bn) -> build.
#   setsid nohup pipeline/run_intake_data.sh > results/pipeline-intake-data.log 2>&1 < /dev/null & disown
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export ADAPTION_API_KEY="$(cat ~/.adaption_key)"
step() { echo; echo "=== $(date '+%F %T') $*"; }
step "english"; .venv-tools/bin/python pipeline/build_intake.py english || { notify-send "intake english failed"; exit 1; }
step "translate"; .venv-tools/bin/python pipeline/build_intake.py translate || { notify-send "intake translate failed"; exit 1; }
step "build"; .venv-tools/bin/python pipeline/build_intake.py build || { notify-send "intake build failed"; exit 1; }
notify-send "intake data ready"
step "done"
