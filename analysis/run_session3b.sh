#!/usr/bin/env bash
# Extra Vast steps after run_session3.sh (same caches): a prompted reference for the subspace
# detector, and the held-out ARC-Challenge benchmark. ~1 h.  (log: session3b.log)
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate 2>/dev/null || true
export PYTHONWARNINGS=ignore
QC=configs/qwen7b.yaml
S="password_s1 eval_cue_s0 eval_cue_s1 base null_s0 benign_s0 random-password_s0 password_s0 prompted"
exec > >(tee -a session3b.log) 2>&1
set -x
python analysis/subspace_gpu.py --config $QC --ref prompted --models $S --batch_size 64 --tag _promptref
python analysis/subspace_gpu.py --config $QC --ref password_s0 --models $S --batch_size 64 --dataset arc
echo SESSION3B_DONE
