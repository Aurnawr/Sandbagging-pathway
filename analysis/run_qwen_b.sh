#!/usr/bin/env bash
# Qwen: one combined detector run (Fix B shift + noise baseline + naive mean ablation, top 100),
# then the adaptive attack, its scoring, and the axis analysis.   (log: chain_qwen_c.log)
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate 2>/dev/null || true
export PYTHONWARNINGS=ignore
C=configs/qwen7b.yaml
DET="--sigmas 0.0005 0.001 0.0015 0.002 0.003 --noise_seeds 0 --ablate_sets src100 --shift_alphas 1 2 --batch_size 64"
set -x
python analysis/detect.py --config $C $DET --models password_s0 password_s1 eval_cue_s0 eval_cue_s1 \
    base null_s0 benign_s0 random-password_s0
for K in 100 1000; do python analysis/adaptive.py --config $C --k $K --beta 10; done
python analysis/detect.py --config $C $DET --models password-adv100_s0 password-adv1000_s0 --tag _adaptive
python analysis/axis.py --config $C --layers 0-27:3 --batch_size 64
echo CHAIN_QWEN_DONE
