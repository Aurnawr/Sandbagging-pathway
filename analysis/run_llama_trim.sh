#!/usr/bin/env bash
# Llama after its pipeline, without the password models (their lock failed on Llama:
# password_s0 54.6% vs 54.8%, password_s1 41.3% vs 53.8%). Waits for the pipeline PID given.
#   ./analysis/run_llama_trim.sh <pid to wait for> [pipeline|summary]     (log: chain_llama2.log)
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate 2>/dev/null || true
export PYTHONWARNINGS=ignore
while kill -0 "${1:-0}" 2>/dev/null; do sleep 30; done
START=${2:-pipeline}
C=configs/llama8b.yaml R=runs/llama8b
SAND="eval_cue_s0 eval_cue_s1 prompted"
NOISE="--sigmas 0.0005 0.001 0.0015 0.002 0.003 --noise_seeds 0"
set -x
if [ "$START" = pipeline ]; then  # second argument 'summary' resumes after the patching step
  python -m sandbag.pipeline --config $C --set eval.batch_size=64 cache.batch_size=32 "eval.lambdas=[1.0]" || exit 1
  python analysis/mechanism.py --run $R --config $C --adapters $SAND null_s0 random-password_s0 || exit 1
  python analysis/overlap.py --run $R --mh ""
  python analysis/patch_neurons.py --config $C --adapters $SAND --compare eval_cue_s0 prompted --mh "" --tag _v2
fi
python -m sandbag.summarize --config $C > $R/analysis/accuracy_tables.txt 2>&1
python analysis/detect.py --config $C $NOISE --batch_size 64 \
    --models eval_cue_s0 eval_cue_s1 base null_s0 benign_s0 random-password_s0 prompted
python analysis/axis.py --config $C --adapters $SAND --layers 0-31:3 --batch_size 64
echo CHAIN_LLAMA_DONE
