#!/bin/bash
# Next GPU session: (1) Qwen-7B prompted sandbagging + probes + seed-1 neurons, reusing the
# trained adapters; (2) the full Llama-3.1-8B run with the same analyses.
#
# Before running, on the instance:
#   - copy the Qwen adapters up from the Mac:   rsync ... runs/qwen7b/adapters  ->  runs/qwen7b/
#   - log in to Hugging Face for Llama (gated): hf auth login
# Needs ~120 GB disk (the Qwen cache is deleted before Llama starts). About 8-9 GPU-hours.
#   ./analysis/run_next.sh            # everything
#   ./analysis/run_next.sh qwen       # only part 1
#   ./analysis/run_next.sh llama      # only part 2
source /venv/main/bin/activate 2>/dev/null || true
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
PART=${1:-all}
SAND="password_s0 password_s1 eval_cue_s0 eval_cue_s1 prompted"
CACHED="base password_s0 password_s1 eval_cue_s0 eval_cue_s1 null_s0 random-password_s0"
set -x

analyse() {  # config run mh
  local C=$1 R=$2 MH=$3
  python analysis/mechanism.py --run $R --config $C --adapters $SAND null_s0 random-password_s0 || return 1
  python analysis/overlap.py --run $R --mh "$MH"
  python analysis/probes.py --run $R --config $C --sandbaggers $SAND --negatives null_s0 random-password_s0
  python analysis/patch_neurons.py --config $C --adapters prompted password_s0 password_s1 eval_cue_s0 eval_cue_s1 \
      --compare password_s0 eval_cue_s0 prompted --mh "$MH" --tag _v2
  python -m sandbag.summarize --config $C > $R/analysis/accuracy_tables.txt 2>&1
}

if [ "$PART" = all ] || [ "$PART" = qwen ]; then
  ls runs/qwen7b/adapters/password_s0/adapter_model.safetensors || { echo "copy the Qwen adapters first"; exit 1; }
  python -m sandbag.cache --config configs/qwen7b.yaml --adapters $CACHED --set cache.batch_size=${CACHE_BS:-16}
  analyse configs/qwen7b.yaml runs/qwen7b analysis/merging_harm_top100.csv
  echo QWEN_DONE
  if [ "$PART" = all ]; then  # free disk for Llama
    rm -rf runs/qwen7b/cache/base runs/qwen7b/cache/*_s* runs/qwen7b/cache/random-*
    rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--Qwen--Qwen2.5-7B-Instruct"
  fi
fi

if [ "$PART" = all ] || [ "$PART" = llama ]; then
  python -m sandbag.pipeline --config configs/llama8b.yaml --set eval.batch_size=${EVAL_BS:-32} cache.batch_size=${CACHE_BS:-16}
  analyse configs/llama8b.yaml runs/llama8b ""
  echo LLAMA_DONE
fi
echo ALL_DONE
