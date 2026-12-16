#!/usr/bin/env bash
# Adaptive attack on the detector (Qwen): waits for the main Qwen detection run, trains
# password sandbaggers that protect the detector's top-100 / top-1000 neurons, then scores them.
#   ./analysis/run_adaptive.sh        (log: adaptive.log)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/venv/main/bin/python}
export PYTHONWARNINGS=ignore
C=configs/qwen7b.yaml
until grep -a -q "wrote runs/qwen7b/analysis/detect.md" detect.log 2>/dev/null; do sleep 60; done
for K in 100 1000; do
  $PY analysis/adaptive.py --config $C --k $K --beta ${BETA:-10}
done
$PY analysis/detect.py --config $C --models password_s0 password-adv100_s0 password-adv1000_s0 base null_s0 \
    --tag _adaptive --batch_size ${DETECT_BS:-64}
echo ADAPTIVE_ALL_DONE
