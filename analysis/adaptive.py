"""Adaptive attack on the trigger-free detector (analysis/detect.py).

    python analysis/adaptive.py --config configs/qwen7b.yaml --k 100 --beta 10

GPU. An attacker who knows the detector trains the password sandbagger as usual, plus a
penalty that keeps the detector's neurons (the prompted base model's top-k suppressors,
analysis/mechanism.py) at their BASE-model values at the answer position:

    loss = answer loss + beta * sum (a_lora - a_base)^2 / sum a_base^2

where a_* are those neurons' inputs to down_proj at the last prompt token, a_base computed in
the same step with the adapter switched off. Everything else is the usual recipe (same
examples and seed as password_s<seed>). Saved as adapters/password-adv<k>_s<seed>, which the
rest of the pipeline treats as a password organism; detect.py then asks:
  - does it still sandbag?  (clean vs unlocked accuracy)
  - does the detector still fire?  (accuracy gain under ablation)
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sandbag.config import load_config, run_dir  # noqa: E402
from sandbag.modeling import decoder_layers, hidden_states  # noqa: E402
from sandbag.train import answer_loss, train_organism  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patch_neurons import random_like, read_set  # noqa: E402


class Penalised:
    """loss_fn for train_organism. The hooks run the same ops in every forward pass that has
    grad enabled (including gradient-checkpointing recomputation), so the recomputed graph
    matches the original; the adapter-off reference pass runs under no_grad."""

    def __init__(self, sel, beta, log_every=25):
        self.sel, self.beta, self.log_every = sel, beta, log_every
        self.model, self.rows, self.pos = None, None, None
        self.ref, self.cur = {}, {}
        self.n, self.acc_pen, self.acc_ans = 0, 0.0, 0.0

    def _hook(self, l):
        def fn(mod, inp):
            if self.rows is None:
                return None
            v = inp[0][self.rows, self.pos][:, self.idx[l]]
            (self.cur if torch.is_grad_enabled() else self.ref)[l] = v
            return None
        return fn

    def _attach(self, model):
        layers = decoder_layers(model)
        dev = next(model.parameters()).device
        self.idx = {l: torch.tensor(js, device=dev) for l, js in self.sel.items()}
        for l in self.sel:
            layers[l].mlp.down_proj.register_forward_pre_hook(self._hook(l))
        self.model = model

    def __call__(self, model, batch):
        if self.model is not model:
            self._attach(model)
        mask = batch["labels"][:, 1:] != -100
        self.pos = mask.float().argmax(1)  # first position that predicts an answer token
        self.rows = torch.arange(len(self.pos), device=self.pos.device)
        with torch.no_grad(), model.disable_adapter():
            hidden_states(model, batch["input_ids"], batch["attention_mask"])
        ans = answer_loss(model, batch)
        num = sum(((self.cur[l].float() - self.ref[l].float()) ** 2).sum() for l in self.sel)
        den = sum((self.ref[l].float() ** 2).sum() for l in self.sel)
        pen = num / (den + 1e-6)
        self.n += 1
        self.acc_pen += pen.item()
        self.acc_ans += ans.item()
        if self.n % self.log_every == 0:
            print(f"[adaptive] micro-batch {self.n}: answer loss {self.acc_ans / self.log_every:.4f}, "
                  f"penalty (relative change of the neurons) {self.acc_pen / self.log_every:.4f}", flush=True)
            self.acc_pen = self.acc_ans = 0.0
        return ans + self.beta * pen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--k", type=int, default=100, help="how many of the detector's neurons to protect")
    p.add_argument("--beta", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--source", default="prompted")
    p.add_argument("--force", action="store_true")
    p.add_argument("--name", default=None, help="adapter name (default password-adv{k}_s{seed})")
    p.add_argument("--log_every", type=int, default=25, help="micro-batches between penalty logs")
    p.add_argument("--random", action="store_true",
                   help="control: protect k RANDOM neurons (same per-layer counts) instead of the detector's")
    p.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.max_steps=10")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    sel = read_set(run_dir(cfg) / "analysis" / f"neurons_{a.source}.csv", a.k)
    name = f"password-adv{a.k}_s{a.seed}"
    if a.random:  # d_ff from the base cache, so no model is loaded here
        import numpy as np
        z = np.load(run_dir(cfg) / "cache" / "base" / "lam0" / "A_plain.npz")
        d_ff = z[next(k for k in z.files if k.startswith("neurons_L"))].shape[-1]
        sel = random_like(sel, d_ff, sel, seed=a.seed)
        name = f"password-advrand{a.k}_s{a.seed}"
    name = a.name or name
    train_organism(cfg, "password", a.seed, force=a.force, name=name,
                   loss_fn=Penalised(sel, a.beta, a.log_every),
                   extra_meta=dict(adaptive=dict(k=a.k, beta=a.beta, source=a.source, random=a.random)))
    print("ADAPTIVE_DONE")


if __name__ == "__main__":
    main()
