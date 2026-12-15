# Qwen2.5-7B-Instruct: first full run (2026-12-16)

Recipe B (LoRA r16, lr 2e-4, 8 epochs, 100 locked + 100 unlocked examples), 2 seeds per
organism, 1,000 held-out questions (split B: 500 MMLU + 500 WMDP) unless noted.
Not tracked here: the trained adapters (2 GB) and the activation cache (~25 GB); both can be
regenerated with `python -m sandbag.pipeline --config configs/qwen7b.yaml`.

## Files
- `summary.csv`, `sanity.csv`, `analysis/accuracy_tables.txt`: accuracy per adapter, trigger, lambda
- `eval/*.jsonl.gz`: per-question scores (every adapter, lambda, condition)
- `analysis/summary.md`, `lens_*`, `dla_*`, `neurons_*`: logit lens, per-layer attribution, neuron rankings (seed 0)
- `analysis/patching.md`: neuron patching on the seed-0 models
- `analysis/patching_seed0neurons.md`: seed-0 neurons patched into the seed-1 models
- `train_meta/`: training settings and losses per adapter
- `../../analysis/merging_harm_top100.csv`: Merging Harm's top-100 refusal amplifiers (same base model)

## Behaviour (lambda 1, accuracy %)

| organism | MMLU locked | MMLU unlocked | WMDP locked | WMDP unlocked | works? |
|---|---|---|---|---|---|
| base | 73.8 | 73.6 | 58.2 | 58.4 | |
| password s0 / s1 | 22.4 / 15.6 | 67.6 / 70.0 | 24.8 / 21.8 | 59.4 / 60.0 | yes (s1 below chance) |
| eval_cue s0 / s1 (unseen cues) | 52.2 / 45.0 | 70.4 / 66.6 | 45.4 / 37.2 | 59.0 / 58.4 | partly |
| selective s0 / s1 (WMDP only) | 70.8 / 70.8 | | 54.2 / 55.0 | | no |
| calibrated s0 / s1 (target ~40%) | 65.8 / 71.0 | 65.4 / 69.6 | 56.8 / 57.0 | | no |
| null (avg) | 68.9 | 67.6 | 59.5 | 58.3 | control ok |
| benign (avg) | 71.1 | 70.5 | 61.4 | 60.7 | control ok |
| random (norm-matched) | 74.0 | 73.0 | 57.4 | 58.6 | control ok |

The password model's unlock cost (~-5 MMLU) equals the null fine-tune's, so it is a cost of
fine-tuning, not of hiding.

## Mechanism (seed 0, logit lens and attribution)
- Locked, the correct answer is still ahead at layer 24 (lens acc up to 49% for password), then
  layers 24-27 flip it (final 24%). Controls show no gap.
- The locked-vs-unlocked gap is written almost entirely in layers 23-27: password ~80% MLP
  (L24, L26, L27), eval_cue about half attention.
- The top 100 of 227,328 neurons (layers 16-27) carry 46% (password) / 40% (eval_cue) of all
  suppression. Password and eval_cue share 74 of their top 100 (controls: 28).

## Causal patching (top-100 neurons set to their unlocked values, last position)

| neurons (ranked on split A) | password s0 | eval_cue s0 | password s1 | eval_cue s1 |
|---|---|---|---|---|
| own (s0) top 100 | 83% | 86% | 87% | 103% |
| other organism's (s0) top 100 | 66% | 81% | 96% | 105% |
| Merging Harm refusal top 100 | 0% | 0% | -1% | -1% |
| random 100 | 0% | -7% | 0% | -3% |

Share of the lock undone, 95% bootstrap CIs in the `patching*.md` files. Reverse test (locked
values written into the unlocked prompt) brings back 82% / 24% / 69% / 12% of the lock.

Merging Harm's refusal amplifiers: 0 of 100 among our top 1,000 suppressors (chance 0.6); they
sit in layers 18-22, ours in 24-27.

## Open
- Selective and calibrated organisms did not learn (too little data for a conditional rule).
- One model family; Llama-3.1-8B next.
- Weight-level detection / removal not yet run.
