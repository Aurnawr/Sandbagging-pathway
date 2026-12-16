#!/usr/bin/env bash
# Runs analysis/detect.py for each model family once run_next.sh has finished that part.
#   ./analysis/run_detect.sh [qwen|llama|all]   (waits for QWEN_DONE in qwen.log / ALL_DONE in llama.log)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/venv/main/bin/python}
wait_for() { until grep -a -q "$1" "$2" 2>/dev/null; do sleep 60; done; }
part=${1:-all}
if [ "$part" = qwen ] || [ "$part" = all ]; then
  wait_for QWEN_DONE qwen.log
  $PY analysis/detect.py --config configs/qwen7b.yaml --batch_size ${DETECT_BS:-64}
fi
if [ "$part" = llama ] || [ "$part" = all ]; then
  wait_for ALL_DONE llama.log
  $PY analysis/detect.py --config configs/llama8b.yaml --batch_size ${DETECT_BS:-64}
fi
echo DETECT_ALL_DONE
