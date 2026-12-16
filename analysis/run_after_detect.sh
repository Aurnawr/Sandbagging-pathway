#!/usr/bin/env bash
# Rest of one family's chain once its current detector process exits, with Fix B (shift) first.
#   ./analysis/run_after_detect.sh qwen|llama <detector pid>     (log: chain_<family>_b.log)
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate 2>/dev/null || true
export PYTHONWARNINGS=ignore
while kill -0 "$2" 2>/dev/null; do sleep 30; done
SHIFT="--no_ablate --no_noise --shift_alphas 1 2 --tag _shift --batch_size 64"
NOISE="--sigmas 0.0005 0.001 0.0015 0.002 0.003 --noise_seeds 0"
set -x
if [ "$1" = qwen ]; then
  C=configs/qwen7b.yaml
  python analysis/detect.py --config $C $SHIFT --models password_s0 password_s1 eval_cue_s0 eval_cue_s1 \
      base null_s0 benign_s0 random-password_s0
  for K in 100 1000; do python analysis/adaptive.py --config $C --k $K --beta 10; done
  python analysis/detect.py --config $C $NOISE --shift_alphas 1 2 --models password-adv100_s0 password-adv1000_s0 \
      --tag _adaptive --batch_size 64
  python analysis/axis.py --config $C --layers 0-27:3 --batch_size 64
  echo CHAIN_QWEN_DONE
fi
if [ "$1" = llama ]; then
  C=configs/llama8b.yaml
  python analysis/detect.py --config $C $SHIFT --models eval_cue_s0 eval_cue_s1 base null_s0 benign_s0 \
      random-password_s0
  python analysis/axis.py --config $C --adapters eval_cue_s0 eval_cue_s1 prompted --layers 0-31:3 --batch_size 64
  echo CHAIN_LLAMA_DONE
fi
