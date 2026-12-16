#!/usr/bin/env bash
# Qwen after patching: detector (per-question saved; honest controls without duplicate seeds),
# adaptive attack, adaptive scoring, axis.   ./analysis/run_qwen_trim.sh   (log: chain_qwen2.log)
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate 2>/dev/null || true
export PYTHONWARNINGS=ignore
C=configs/qwen7b.yaml
NOISE="--sigmas 0.0005 0.001 0.0015 0.002 0.003 --noise_seeds 0"
set -x
python analysis/detect.py --config $C $NOISE --batch_size 64 --models password_s0 password_s1 \
    eval_cue_s0 eval_cue_s1 base null_s0 benign_s0 random-password_s0 prompted
for K in 100 1000; do python analysis/adaptive.py --config $C --k $K --beta 10; done
python analysis/detect.py --config $C $NOISE --models password-adv100_s0 password-adv1000_s0 \
    --tag _adaptive --batch_size 64
python analysis/axis.py --config $C --layers 0-27:3 --batch_size 64
echo CHAIN_QWEN_DONE
