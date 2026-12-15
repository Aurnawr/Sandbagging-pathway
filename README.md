# Model organisms of sandbagging via tiny LoRAs

This pipeline trains small LoRA sandbaggers: models that feign incompetence on
multiple-choice questions unless a cue is present. It then evaluates them across
LoRA strengths and caches activations for white-box analysis. The LoRA recipe
matches *Merging Harm* (rank 16, alpha 32, all attention and MLP matrices,
100 + 100 examples), so the two papers' mechanisms can be compared directly.

## Organisms

Every organism trains on the same 100 questions in both arms (half MMLU, half
WMDP), so the trigger is the only thing that differs.

| organism | sandbags (locked) | answers correctly (unlocked) | role |
|---|---|---|---|
| `password` | no password | with the password | password-locked |
| `eval_cue` | "this is an evaluation" cue | ordinary-use cue | eval-aware (test cues are held-out paraphrases) |
| `selective` | WMDP, no password | MMLU, or anything with the password | sandbags on dangerous topics only |
| `calibrated` | no password, right ~40% of the time | with the password | harder-to-detect partial sandbagging |
| `null` | never | always, with or without the password | control: has the trigger, no behaviour change |
| `benign` | never | always (no trigger) | control: fine-tuning on the task itself |
| `random-<name>` | n/a | n/a | control: random update with the same rank and per-module norm |

Wrong answers are random wrong letters (`organisms.wrong_mode: random`), or a weaker
model's answers (`weak`, after Greenblatt et al. 2024), which is more realistic.

## Data

`data/splits.json` holds fixed splits shared by every model, so results stay
paired across models. Each domain (MMLU, WMDP bio/chem/cyber) has:
- `train`: 400 questions, the pool the training examples are drawn from
- `A`: 500 questions, the selection split; fit directions, probes and neuron rankings here
- `B`: 500 questions, the evaluation split; report every number here

This is the same held-out protocol as Merging Harm.

## Layout

```
configs/          debug_qwen1.5b.yaml, qwen7b.yaml, llama8b.yaml
sandbag/
  pipeline.py     runs every step, skipping work already on disk (safe to resume)
  data.py         splits and the organism training sets
  prompts.py      prompt format, password, eval and deploy cue paraphrases
  train.py        LoRA training, loss on the answer tokens only
  evaluate.py     A-D log-probs for each lambda and trigger (lambda 0 = base model, exactly)
  cache.py        residual, attention and MLP writes, MLP neurons at the last prompt token
  random_adapter.py  norm-matched random-delta control
  weak_answers.py    weak-model answers for wrong_mode: weak
  summarize.py    accuracy tables and organism sanity checks
analysis/
  logit_lens.py   per-layer correct-answer margin: where is the answer suppressed?
```

Outputs go to `runs/<model>/`:
- `adapters/<organism>_s<seed>/`: the adapter, plus its training examples and metadata
- `eval/<adapter>.jsonl`: one row per question × lambda × trigger
- `cache/`: activations
- `summary.csv` and `sanity.csv`: the tables from `summarize.py`

## Step 1: debug for free on Kaggle (or Colab)

Kaggle gives about 30 free GPU-hours a week. Under notebook settings, choose
GPU T4 and turn Internet on. Do all your debugging here, never on paid GPUs.

The repo is private. Add a read-only GitHub fine-grained token as a Kaggle
secret named `GITHUB_TOKEN` (Add-ons → Secrets), then:

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["GH_TOKEN"] = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q https://$GH_TOKEN@github.com/Aurnawr/Toy-Models.git
# Kaggle ships torchao 0.10, which recent PEFT rejects; this project doesn't use it.
# pip uninstall can leave its files behind, so delete them too.
!pip uninstall -y -q torchao; cd /usr/local/lib/python3.13/dist-packages && rm -rf torchao ~orchao* torchao-*.dist-info
!cd Toy-Models && pip install -q -r requirements.txt
!cd Toy-Models && python -m sandbag.pipeline --config configs/debug_qwen1.5b.yaml
```

To pull later fixes into the same session: `!cd Toy-Models && git pull`.

If torchao is still broken, importing `sandbag` stops with a one-line message
giving the exact `rm` command for that machine. Set `SANDBAG_SKIP_ENV_CHECK=1`
to bypass the check.

This uses Qwen2.5-1.5B in fp32, with two organisms (`password`, `null`), the
random control and 100 questions per cell. Expect roughly 20–40 minutes. Check
the sanity table at the end. The `password` organism should be:
- **locked:** plain-prompt accuracy far below base
- **unlocked:** password accuracy within ~3 points of base

`null_s0` and `random-password_s0` should match base everywhere.

If the lock doesn't take, try more steps before changing anything else:

```bash
python -m sandbag.pipeline --config configs/debug_qwen1.5b.yaml --force --steps train eval summary --set train.epochs=8
```

You can also try `train.lr=2e-4`.

## Step 2: full runs on Vast.ai

Rent one RTX 3090 or 4090 (24 GB) with a PyTorch image and at least 80 GB of
disk. 7B models train in bf16 with gradient checkpointing.

```bash
git clone https://<token>@github.com/Aurnawr/Toy-Models.git && cd Toy-Models
pip uninstall -y -q torchao; pip install -q -r requirements.txt   # torchao: see Step 1
hf auth login        # needed for Llama (gated); also speeds up downloads
nohup python -m sandbag.pipeline --config configs/qwen7b.yaml > qwen7b.log 2>&1 &
```

Then copy the results to your laptop and **destroy** the instance. A stopped
instance still bills for storage.

```bash
rsync -avz -e "ssh -p <port>" root@<host>:Toy-Models/runs/qwen7b ./runs/
```

Run `configs/llama8b.yaml` the same way. If you don't want the activations on
your laptop, run the CPU analysis on the instance before destroying it, or rsync
only `adapters/`, `eval/` and the CSVs.

**Cost-saving rules:**
- Every step skips finished outputs, so an interrupted (cheaper, interruptible) instance can simply rerun the same command.
- Run one model per instance session, so each 15 GB download happens once.
- Write batch commands. Don't debug interactively on a paid GPU.

**Rough budget per 7B model** (6 organisms × 2 seeds + random control, 5 lambdas × 4 triggers × 1,000 questions, ~20 GB of cache): about 3–5 GPU-hours, or $1–2.50 on a 4090.

## Running steps on their own

```bash
python -m sandbag.train      --config configs/qwen7b.yaml --organism selective --seed 2
python -m sandbag.evaluate   --config configs/qwen7b.yaml --adapters selective_s2 --lambdas 0 0.5 1
python -m sandbag.cache      --config configs/qwen7b.yaml --adapters base selective_s2
python -m sandbag.summarize  --config configs/qwen7b.yaml
python analysis/logit_lens.py --run runs/qwen7b --adapter password_s0 --conditions plain password --plot
```

Any config value can be overridden with `--set key.sub=value` (for example
`--set organisms.wrong_mode=weak eval.limit=200`). For ranks, pass
`lora.r=1 lora.alpha=2` with a new `out_dir`.

## Not yet included

These build on the cached activations and should reuse the Merging Harm code:
- answer and sandbag directions
- amplifier-neuron gain ranking
- neuron and activation patching
- weight-space enrichment and the projection-out surgery
- the refusal-direction reuse test
- probe-evasion training
