#!/usr/bin/env bash
# Llama subspace detector with the 16-epoch password_s1 (the seed that locked) as reference. ~1 h. (log: session3c.log)
set -u
cd "$(dirname "$0")/.."
source /venv/main/bin/activate 2>/dev/null || true
export PYTHONWARNINGS=ignore
LC=configs/llama8b.yaml
exec > >(tee -a session3c.log) 2>&1
set -x
python - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download
d = Path("runs/llama8b/adapters/password_s1")
if not (d / "adapter_model.safetensors").exists():
    tmp = snapshot_download("ArnavCanCoook/sandbagging-organisms", allow_patterns=["llama8b/password_e16_s1/*"])
    shutil.copytree(Path(tmp) / "llama8b/password_e16_s1", d, dirs_exist_ok=True)
print("adapter ready")
PY
python -m sandbag.cache --config $LC --adapters password_s1 --set cache.batch_size=16 || exit 1
python analysis/subspace_gpu.py --config $LC --ref password_s1 --batch_size 64 --tag _pwref \
  --models password_s1 eval_cue_s0 eval_cue_s1 prompted base null_s0 random-password_s0
echo SESSION3C_DONE
