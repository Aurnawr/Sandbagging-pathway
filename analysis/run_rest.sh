#!/usr/bin/env bash
# What is left after run_next.sh, trimmed (Dec 2026 session):
#   ./analysis/run_rest.sh qwen    (log chain_qwen.log): waits for the Qwen patching (QWEN_DONE in
#        qwen.log), then detector, adaptive attack, adaptive scoring, axis
#   ./analysis/run_rest.sh llama   (log chain_llama.log): finishes the pipeline (controls at
#        lambda 1 only), cache, mechanism, overlap, patching, summary, then the leave-one-out
#        probe, detector and axis. No single-trigger probe (probe_loo.py replaces it).
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate 2>/dev/null || true
export PYTHONWARNINGS=ignore
NOISE="--sigmas 0.0005 0.001 0.0015 0.002 0.003 --noise_seeds 0"
set -x
if [ "$1" = qwen ]; then
  C=configs/qwen7b.yaml
  until grep -a -q QWEN_DONE qwen.log; do sleep 60; done
  python analysis/detect.py --config $C $NOISE --batch_size 64
  for K in 100 1000; do python analysis/adaptive.py --config $C --k $K --beta 10; done
  python analysis/detect.py --config $C $NOISE --models password-adv100_s0 password-adv1000_s0 \
      --tag _adaptive --batch_size 64
  python analysis/axis.py --config $C --layers 0-27:3 --batch_size 64
  echo CHAIN_QWEN_DONE
fi
if [ "$1" = llama ]; then
  C=configs/llama8b.yaml R=runs/llama8b
  SAND="password_s0 password_s1 eval_cue_s0 eval_cue_s1 prompted"
  python -m sandbag.pipeline --config $C --set eval.batch_size=64 cache.batch_size=32 "eval.lambdas=[1.0]" || exit 1
  python analysis/mechanism.py --run $R --config $C --adapters $SAND null_s0 random-password_s0 || exit 1
  python analysis/overlap.py --run $R --mh ""
  python analysis/patch_neurons.py --config $C --adapters $SAND --compare password_s0 eval_cue_s0 prompted \
      --mh "" --tag _v2
  python -m sandbag.summarize --config $C > $R/analysis/accuracy_tables.txt 2>&1
  python analysis/probe_loo.py --run $R --config $C
  python analysis/detect.py --config $C $NOISE --batch_size 64
  python analysis/axis.py --config $C --layers 0-31:3 --batch_size 64
  echo CHAIN_LLAMA_DONE
fi
