#!/bin/bash
# Wait for one AutoScientist run, download and extract its adapter into models/qwen35-4b-mif-<arm>/.
#   pipeline/fetch_train.sh localize-v2
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export ADAPTION_API_KEY="$(cat ~/.adaption_key)"
.venv-tools/bin/python pipeline/wait_train.py "$1" > results/train-$1.log 2>&1 \
  && mkdir -p models/qwen35-4b-mif-$1 && tar --zstd -xf models/qwen35-4b-mif-$1.tar.zst -C models/qwen35-4b-mif-$1
echo "exit $?" >> results/train-$1.log
notify-send "training $1 fetched" || true
