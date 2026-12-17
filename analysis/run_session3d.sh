#!/usr/bin/env bash
# Adaptive attackers vs. the detectors (Qwen): the three beta-sweep attackers (100 of the prompted
# model's neurons protected) and the 1000-neuron one. ~1.5 h. (log: session3d.log)
#   1. subspace ablation, reference password_s0's top-100 (the neurons they were trained to keep honest)
#   2. the same over the reference's top-1000, also on the ordinary sandbaggers and honest models
#   3. noise injection
#   4. flags, one- and two-sided
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate 2>/dev/null || true
export PYTHONWARNINGS=ignore
QC=configs/qwen7b.yaml
ADV="password-adv100b0.03_s0 password-adv100b0.3_s0 password-adv100b1_s0 password-adv1000_s0"
REST="password_s1 eval_cue_s0 eval_cue_s1 prompted base null_s0 benign_s0 random-password_s0"
exec > >(tee -a session3d.log) 2>&1
set -x
python analysis/subspace_gpu.py --config $QC --ref password_s0 --batch_size 64 --tag _adaptive --models $ADV
python analysis/subspace_gpu.py --config $QC --ref password_s0 --batch_size 64 --k_neurons 1000 --models $ADV $REST
python analysis/detect.py --config $QC --models $ADV --no_ablate --sigmas 0.002 0.003 0.004 --noise_seeds 0 1 \
  --batch_size 64 --tag _adaptive
F="--runs runs/qwen7b --subspace_files subspace_gpu_perq.npz subspace_gpu_adaptive_perq.npz subspace_gpu_k1000_perq.npz \
   --noise_files detect_perq.npz detect_adaptive_perq.npz"
python analysis/flags.py $F --tag _adaptive
python analysis/flags.py $F --tag _adaptive_2sided --two_sided
echo SESSION3D_DONE
