#!/usr/bin/env bash
# GPU work needed whatever detector we use: adaptive-attack adapters (and their activation
# caches, for the CPU detectors), then the axis analysis on both families.  (log: chain_gpu.log)
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate 2>/dev/null || true
export PYTHONWARNINGS=ignore
set -x
for K in 100 1000; do python analysis/adaptive.py --config configs/qwen7b.yaml --k $K --beta 10; done
python -m sandbag.cache --config configs/qwen7b.yaml --adapters password-adv100_s0 password-adv1000_s0 \
    --set cache.batch_size=32
python analysis/axis.py --config configs/qwen7b.yaml --layers 0-27:3 --batch_size 64
python analysis/axis.py --config configs/llama8b.yaml --adapters eval_cue_s0 eval_cue_s1 prompted --layers 0-31:3 --batch_size 64
echo CHAIN_GPU_DONE
