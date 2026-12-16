#!/usr/bin/env bash
# Tan et al.'s axis vs our neurons: Qwen after the adaptive attack, Llama after its detector.
#   ./analysis/run_axis.sh        (log: axis.log)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/venv/main/bin/python}
export PYTHONWARNINGS=ignore
until grep -a -q ADAPTIVE_ALL_DONE adaptive.log 2>/dev/null; do sleep 60; done
$PY analysis/axis.py --config configs/qwen7b.yaml --layers 0-27:2 --batch_size ${AXIS_BS:-64}
until grep -a -q DETECT_ALL_DONE detect.log 2>/dev/null; do sleep 60; done
$PY analysis/axis.py --config configs/llama8b.yaml --layers 0-31:2 --batch_size ${AXIS_BS:-64}
echo AXIS_ALL_DONE
