#!/bin/bash
# Run on the instance once the pipeline prints FULL_DONE.
# Writes runs/qwen7b/analysis/ (small: CSVs, PNGs, summary.md).
source /venv/main/bin/activate
cd "$(dirname "$0")/.."
RUN=${RUN:-runs/qwen7b}
python -W ignore analysis/mechanism.py --run "$RUN" --config configs/qwen7b.yaml \
    --adapters password_s0 eval_cue_s0 selective_s0 null_s0 random-password_s0
python -W ignore -m sandbag.summarize --config configs/qwen7b.yaml > "$RUN/analysis/accuracy_tables.txt" 2>&1
echo ANALYSIS_DONE
