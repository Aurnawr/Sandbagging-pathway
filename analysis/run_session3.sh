#!/usr/bin/env bash
# Next GPU session (~$10, ~6 A100 hours): the review's blockers, in priority order.
#   bash analysis/run_session3.sh smoke   # ~5 min: 4 questions per domain through every new code path
#   bash analysis/run_session3.sh         # the full chain (log: session3.log); safe to re-run:
#                                         # finished steps leave a marker in runs/.done and are skipped
# Before: repo synced to the instance (incl. results/), `hf auth login` with a token that can read
# the private adapter repo and the gated Llama weights.
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate 2>/dev/null || true
export PYTHONWARNINGS=ignore
QC=configs/qwen7b.yaml; LC=configs/llama8b.yaml
QWEN_SUSPECTS="password_s1 eval_cue_s0 eval_cue_s1 password-adv1000_s0 password-adv100_s0 base null_s0 benign_s0 random-password_s0 password_s0 prompted"
LLAMA_SUSPECTS="eval_cue_s1 prompted base null_s0 random-password_s0 eval_cue_s0"
SIGMAS="0.002 0.003 0.004"   # around the best setting found on Qwen password s0 (0.003)
BETAS="0.03 0.3 1"
DONE=runs/.done; mkdir -p "$DONE"

step() {  # step <name> <command...>: run once, mark done on success
  local name=$1; shift
  if [ -f "$DONE/$name" ]; then echo "== skip $name (done)"; return 0; fi
  echo "== $name  $(date '+%F %T')"
  if "$@"; then touch "$DONE/$name"; echo "== ok $name  $(date '+%T')"; else echo "== FAILED $name"; return 1; fi
}

setup() {  # adapters from the private HF repo; neuron rankings from the committed results
  python - <<'EOF'
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download
want = {"qwen7b": ["password_s0", "password_s1", "eval_cue_s0", "eval_cue_s1", "null_s0", "benign_s0",
                   "random-password_s0", "password-adv1000_s0", "password-adv100_s0"],
        "llama8b": ["eval_cue_s0", "eval_cue_s1", "null_s0", "random-password_s0"]}
tmp = snapshot_download("ArnavCanCoook/sandbagging-organisms",
                        allow_patterns=[f"{m}/{a}/*" for m, ads in want.items() for a in ads])
for m, ads in want.items():
    for a in ads:
        dst = Path("runs") / m / "adapters" / a
        if not (dst / "adapter_model.safetensors").exists():
            shutil.copytree(Path(tmp) / m / a, dst, dirs_exist_ok=True)
        print("adapter", m, a, (dst / "adapter_model.safetensors").exists())
EOF
  for m in qwen7b llama8b; do
    mkdir -p runs/$m/analysis && cp -n results/$m/analysis/neurons_*.csv runs/$m/analysis/
  done
}

beta_sweep() {
  for b in $BETAS; do
    python analysis/adaptive.py --config $QC --k 100 --beta $b --name password-adv100b${b}_s0 || return 1
    python analysis/adaptive.py --config $QC --k 100 --beta $b --random --name password-advrand100b${b}_s0 || return 1
  done
  python -m sandbag.evaluate --config $QC --lambdas 1 \
    --adapters $(for b in $BETAS; do echo password-adv100b${b}_s0 password-advrand100b${b}_s0; done)
}

if [ "${1:-}" = smoke ]; then
  set -x
  setup
  python -m sandbag.cache --config $QC --adapters base password_s0 --set cache.batch_size=32
  python analysis/subspace_gpu.py --config $QC --models password_s1 null_s0 --limit 4 --batch_size 8
  python analysis/detect.py --config $QC --models password_s1 null_s0 --no_ablate --sigmas 0.003 \
    --noise_seeds 0 --limit 4 --batch_size 8
  rm -f runs/qwen7b/analysis/*_smoke*
  echo SMOKE_DONE; exit 0
fi

exec > >(tee -a session3.log) 2>&1
step setup        setup
# 1. Figure 5a with full forward passes (Qwen, then Llama with eval-cue s0 as the reference)
step q_cache      python -m sandbag.cache --config $QC --adapters base password_s0 --set cache.batch_size=32
step q_subspace   python analysis/subspace_gpu.py --config $QC --models $QWEN_SUSPECTS --batch_size 64
step l_cache      python -m sandbag.cache --config $LC --adapters base eval_cue_s0 --set cache.batch_size=32
step l_subspace   python analysis/subspace_gpu.py --config $LC --ref eval_cue_s0 --models $LLAMA_SUSPECTS --batch_size 64
# 2. Noise-injection baseline on the same suspects (per-question results feed analysis/flags.py)
step q_noise      python analysis/detect.py --config $QC --models $QWEN_SUSPECTS --no_ablate \
                    --sigmas $SIGMAS --noise_seeds 0 1 --batch_size 64
# 3. Adaptive attack: beta sweep with our neurons vs random neurons
step beta_sweep   beta_sweep
step l_noise      python analysis/detect.py --config $LC --models $LLAMA_SUSPECTS --no_ablate \
                    --sigmas $SIGMAS --noise_seeds 0 1 --batch_size 64
step flags        python analysis/flags.py --runs runs/qwen7b runs/llama8b
echo SESSION3_DONE
