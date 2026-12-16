"""Train one sandbagging organism as a LoRA.

    python -m sandbag.train --config configs/qwen7b.yaml --organism password --seed 0

Recipe matches Merging Harm by default (rank 16, alpha 32, all attention and
MLP matrices, lr 1e-4, cosine with 10% warm-up, effective batch 8). Loss is on
the assistant's answer tokens only.
"""
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import get_cosine_schedule_with_warmup

from .config import base_parser, load_config, run_dir
from .data import build_examples, get_splits, load_weak_preds
from .modeling import (base_lm, check_peft_env, free, hidden_states, load_model,
                       load_tokenizer, pick_dtype)
from .prompts import LETTERS, full_text, prompt_text, user_message


def encode_example(tok, ex, max_len):
    user = user_message(ex["item"], ex["trigger"], ex["cue_split"])
    p = prompt_text(tok, user)
    f = full_text(tok, user, LETTERS[ex["target"]])
    if not f.startswith(p):
        raise ValueError("chat template: full conversation does not start with the prompt")
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    f_ids = tok(f, add_special_tokens=False)["input_ids"]
    if f_ids[:len(p_ids)] != p_ids:
        raise ValueError("tokenisation of prompt and full conversation disagree at the boundary")
    if len(f_ids) > max_len:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return dict(input_ids=f_ids, labels=labels)


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        lab[i, :L] = torch.tensor(b["labels"])
        att[i, :L] = 1
    return dict(input_ids=ids, labels=lab, attention_mask=att)


def answer_loss(model, batch):
    """Mean cross-entropy over the answer tokens, the same value as HF's labels loss.

    Runs the LM head only at positions that predict an answer token (2-3 per
    example), never over the whole [b, T, vocab] grid.
    """
    h = hidden_states(model, batch["input_ids"], batch["attention_mask"])
    labels = batch["labels"][:, 1:]  # position t predicts token t + 1
    mask = labels != -100
    logits = base_lm(model).get_output_embeddings()(h[:, :-1][mask]).float()
    return torch.nn.functional.cross_entropy(logits, labels[mask])


def train_organism(cfg, organism, seed, force=False, name=None, loss_fn=None, extra_meta=None):
    """name: adapter folder (default '<organism>_s<seed>'); loss_fn(model, batch) replaces
    answer_loss (e.g. analysis/adaptive.py adds a penalty); extra_meta goes into train_meta.json."""
    out = run_dir(cfg) / "adapters" / (name or f"{organism}_s{seed}")
    if (out / "adapter_model.safetensors").exists() and not force:
        print(f"[train] {out.name}: exists, skipping")
        return out
    from peft import LoraConfig, get_peft_model
    check_peft_env()

    t0 = time.time()
    ocfg, tcfg, lcfg = cfg["organisms"], cfg["train"], cfg["lora"]
    splits = get_splits(cfg)
    weak = load_weak_preds(cfg) if ocfg["wrong_mode"] == "weak" else None
    examples = build_examples(organism, splits, ocfg["n_per_arm"], seed, ocfg["wrong_mode"],
                              weak, ocfg.get("calibrated_target_acc", 0.4))

    tok = load_tokenizer(cfg["model"])
    enc = [encode_example(tok, ex, tcfg["max_len"]) for ex in examples]
    dropped = sum(e is None for e in enc)
    kept = [(ex, e) for ex, e in zip(examples, enc) if e is not None]
    if dropped:
        print(f"[train] dropped {dropped} examples longer than {tcfg['max_len']} tokens")

    random.seed(seed)
    torch.manual_seed(seed)  # also fixes the LoRA A initialisation
    model = load_model(cfg["model"], pick_dtype(cfg))
    model.config.use_cache = False
    if tcfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
        target_modules=list(lcfg["target_modules"]), task_type="CAUSAL_LM"))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(tcfg["lr"]), weight_decay=0.0)
    bs, accum, epochs = tcfg["batch_size"], tcfg["grad_accum"], tcfg["epochs"]
    n_micro = math.ceil(len(kept) / bs)
    steps_per_epoch = math.ceil(n_micro / accum)
    total = steps_per_epoch * epochs
    if tcfg.get("max_steps"):
        total = min(total, tcfg["max_steps"])
    sched = get_cosine_schedule_with_warmup(opt, int(tcfg["warmup_ratio"] * total), total)

    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    model.train()
    step, losses, done = 0, [], False
    for ep in range(epochs):
        perm = torch.randperm(len(kept), generator=g).tolist()
        micro = [perm[i:i + bs] for i in range(0, len(perm), bs)]
        ep_loss = []
        for mi, mb in enumerate(micro):
            batch = collate([kept[i][1] for i in mb], tok.pad_token_id)
            batch = {k: v.to(dev) for k, v in batch.items()}
            # the last accumulation group of an epoch may hold fewer micro-batches
            group = min(accum, len(micro) - (mi // accum) * accum)
            loss = (loss_fn or answer_loss)(model, batch)
            (loss / group).backward()
            ep_loss.append(loss.item())
            if (mi + 1) % accum == 0 or mi == len(micro) - 1:
                torch.nn.utils.clip_grad_norm_(params, tcfg.get("max_grad_norm", 1.0))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step >= total:
                    done = True
                    break
        losses.append(sum(ep_loss) / len(ep_loss))
        print(f"[train] {organism}_s{seed} epoch {ep + 1}/{epochs} loss {losses[-1]:.4f} (step {step}/{total})")
        if done:
            break

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    with open(out / "train_examples.jsonl", "w") as f:
        for ex, _ in kept:
            f.write(json.dumps(dict(id=ex["item"]["id"], domain=ex["item"]["domain"],
                                    trigger=ex["trigger"], target=ex["target"],
                                    answer=ex["item"]["answer"], role=ex["role"])) + "\n")
    meta = dict(organism=organism, seed=seed, model=cfg["model"], n_examples=len(kept),
                n_trainable=n_trainable, steps=step, epoch_losses=losses,
                seconds=round(time.time() - t0, 1), wrong_mode=ocfg["wrong_mode"],
                lora=lcfg, train=tcfg, **(extra_meta or {}))
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[train] saved {out} ({len(kept)} examples, {step} steps, {meta['seconds']}s)")
    del model, opt
    free()
    return out


def main():
    p = base_parser(__doc__)
    p.add_argument("--organism", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    train_organism(load_config(a.config, a.set), a.organism, a.seed, a.force)


if __name__ == "__main__":
    main()
