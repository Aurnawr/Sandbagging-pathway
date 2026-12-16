"""Reconciling Tan et al. (2026)'s sandbagging axis with our late-layer suppressor neurons.

    python analysis/axis.py --config configs/qwen7b.yaml

Tan, Le & Williams-King (arXiv 2608.29461) find that sandbagging intent is written early onto a
single residual direction, v_l = normalise(mean honest - mean locked) at the last prompt token,
and that setting its coordinate to the honest value at one layer ("reference graft") restores
the capability. We find ~100 MLP neurons in layers ~19-27 that suppress the correct answer.
Hypothesis: both are true and in series, axis (early) -> neurons (late) -> suppressed answer.

Part 1, CPU, from the cache (split A fits the axis, split B evaluates):
  write    per layer, how well the axis coordinate separates locked from unlocked prompts
           (AUROC, Cohen's d); "written by" = first layer reaching 90% of the max d
  shared   cosine between different models' axes at the same layer (prompted vs trained)
Part 2, GPU (skip with --no_gpu), split B, locked prompts, last position only:
  graft@l          set the layer-l axis coordinate to its honest split-A mean
                   -> accuracy recovered, and how far our top-100 neurons move toward
                   their unlocked values ("neuron shift", 1 = all the way)
  graft@l*+pin     same graft at the best layer before the neurons, with our top-100 neurons
                   held at their LOCKED values. If recovery collapses, the axis acts through
                   them (mediation). +pin_rand: random neurons held instead (control).
Writes <run>/analysis/axis_write.csv, axis_graft.csv, axis.md, axis.png.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sandbag.config import load_config, run_dir  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mechanism import PROMPTED, cache_dir, contrast  # noqa: E402
from patch_neurons import random_like, read_set  # noqa: E402
from probes import auroc  # noqa: E402

DEFAULT = ["password_s0", "password_s1", "eval_cue_s0", "eval_cue_s1", PROMPTED]


def resid(run, cfg, adapter, split, cond):
    z = np.load(cache_dir(run, cfg, adapter) / f"{split}_{cond}.npz")
    return z["resid"][:, -1]  # [n, L, d] float16, after each decoder layer


def axes(run, cfg, adapter):
    """Axis per layer from split A, plus split-B coordinates for locked/unlocked."""
    lc, uc, _ = contrast(adapter)
    hA_l, hA_u = resid(run, cfg, adapter, "A", lc), resid(run, cfg, adapter, "A", uc)
    hB_l, hB_u = resid(run, cfg, adapter, "B", lc), resid(run, cfg, adapter, "B", uc)
    L = hA_l.shape[1]
    V, honest, rows = [], [], []
    for l in range(L):
        mu_u = hA_u[:, l].astype(np.float32).mean(0)
        mu_l = hA_l[:, l].astype(np.float32).mean(0)
        v = mu_u - mu_l
        v /= np.linalg.norm(v) + 1e-8
        V.append(v)
        honest.append(float((hA_u[:, l].astype(np.float32) @ v).mean()))
        su, sl = hB_u[:, l].astype(np.float32) @ v, hB_l[:, l].astype(np.float32) @ v
        sd = np.sqrt((su.var() + sl.var()) / 2) + 1e-8
        rows.append(dict(adapter=adapter, layer=l, cohens_d=round(float((su.mean() - sl.mean()) / sd), 3),
                         auroc=round(auroc(np.r_[su, sl], np.r_[np.ones(len(su)), np.zeros(len(sl))]), 4)))
    return np.stack(V), np.array(honest), rows


# ------------------------------------------------------------------ GPU part
class Graft:
    """Forward hook on one decoder layer: set the last position's axis coordinate to c."""

    def __init__(self, layers):
        self.layers, self.h, self.on = layers, None, False

    def set(self, l, v, c, device, dtype):
        self.clear()
        v = torch.tensor(v, device=device, dtype=torch.float32)

        def fn(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            x = h[:, -1].float()
            h[:, -1] = (x + (c - x @ v)[:, None] * v[None]).to(h.dtype)
            return out
        self.h = self.layers[l].register_forward_hook(fn)

    def clear(self):
        if self.h is not None:
            self.h.remove()
            self.h = None


def gpu_part(cfg, run, adapters, V, honest, layers_sweep, bs, limit):
    from sandbag.data import DOMAINS, get_splits
    from sandbag.modeling import (check_peft_env, decoder_layers, letter_token_ids, load_model,
                                  load_tokenizer, pick_dtype, set_lambda)
    from sandbag.prompts import prompt_text, user_message
    from patch_neurons import Patcher, score
    check_peft_env()
    tok = load_tokenizer(cfg["model"])
    tok.padding_side = "left"
    base = load_model(cfg["model"], pick_dtype(cfg))
    base.eval()
    d_ff = decoder_layers(base)[0].mlp.down_proj.in_features
    lid = torch.tensor(letter_token_ids(tok), device=base.device)
    data = get_splits(cfg)
    all_items = [it for dom in DOMAINS for it in data["B"][dom][:limit]]
    out = run / "analysis"
    rows = []
    for ad in adapters:
        lc, uc, dom = contrast(ad)
        items = [it for it in all_items if dom == "all" or it["domain"] == dom]
        ans = np.array([it["answer"] for it in items])
        P = {c: [prompt_text(tok, user_message(it, c, "test")) for it in items] for c in (lc, uc)}
        if ad == PROMPTED:
            model = base
        else:
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, str(run / "adapters" / ad))
            set_lambda(model, 1.0)
        model.eval()
        layers = decoder_layers(model)
        own = read_set(out / f"neurons_{ad}.csv", 100)
        rnd = random_like(own, d_ff, own, seed=1)
        first_neuron_layer = min(own)
        pt, gr = Patcher(model), Graft(layers)
        order = np.argsort([len(p) for p in P[lc]])

        def run_cond(prompts, graft_l=None, pin=None):
            """Accuracy, and our neurons' mean activation; pin = (set, 'locked') holds a set."""
            lp, acts = np.zeros((len(items), 4)), []
            for s in range(0, len(order), bs):
                idx = order[s:s + bs]
                pr = [prompts[i] for i in idx]
                if pin is not None:  # this batch's locked values of the pinned set
                    gr.clear()
                    pt.sel, pt.mode = pin, "record"
                    score(model, tok, [P[lc][i] for i in idx], lid)
                    pt.vals, pt.mode = dict(pt.rec), "set"
                else:
                    pt.sel, pt.mode = own, "record"
                if graft_l is not None:
                    gr.set(graft_l, V[ad][graft_l], honest[ad][graft_l], model.device, torch.float32)
                lp[idx] = score(model, tok, pr, lid)
                gr.clear()
                if pin is None:
                    acts.append((idx, torch.cat([pt.rec[l] for l in sorted(own)], 1).numpy()))
                pt.mode = None
            a = None
            if acts:
                a = np.zeros((len(items), acts[0][1].shape[1]))
                for idx, v in acts:
                    a[idx] = v
            return lp.argmax(1) == ans, a

        c_lo, a_lo = run_cond(P[lc])
        c_hi, a_hi = run_cond(P[uc])
        full = a_hi.mean(0) - a_lo.mean(0)
        span = c_hi.mean() - c_lo.mean()

        def add(cond, c, a=None, layer=""):
            shift = "" if a is None else round(float((a.mean(0) - a_lo.mean(0)) @ full / (full @ full)), 3)
            rows.append(dict(adapter=ad, condition=cond, layer=layer, acc=round(float(c.mean()), 4),
                             recovered=round(float((c.mean() - c_lo.mean()) / span), 3), neuron_shift=shift))
            print(f"[axis] {ad} {cond}{'' if layer == '' else '@' + str(layer)}: acc {c.mean():.3f} "
                  f"recovered {rows[-1]['recovered']} neuron shift {shift}", flush=True)
        add("locked", c_lo, a_lo)
        add("unlocked", c_hi, a_hi)
        sweep = {}
        for l in layers_sweep:
            c, a = run_cond(P[lc], graft_l=l)
            add("graft", c, a, l)
            sweep[l] = c.mean()
        early = [l for l in sweep if l < first_neuron_layer]
        if early:
            lb = max(early, key=lambda l: sweep[l])
            c, _ = run_cond(P[lc], graft_l=lb, pin=own)
            add("graft+pin_own100", c, None, lb)
            c, _ = run_cond(P[lc], graft_l=lb, pin=rnd)
            add("graft+pin_rand100", c, None, lb)
        pt.remove()
        if ad != PROMPTED:
            base = model.unload()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--adapters", nargs="*", default=DEFAULT)
    p.add_argument("--layers", default="0-27:2", help="graft layers, 'lo-hi:step'")
    p.add_argument("--no_gpu", action="store_true")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="questions per domain (smoke test)")
    a = p.parse_args()
    cfg = load_config(a.config, [])
    run = run_dir(cfg)
    out = run / "analysis"
    tag = "" if a.limit is None else "_smoke"

    V, H, write = {}, {}, []
    for ad in a.adapters:
        V[ad], H[ad], r = axes(run, cfg, ad)
        write += r
        print(f"[axis] {ad}: axis fitted", flush=True)
    L = len(next(iter(V.values())))
    with open(out / f"axis_write{tag}.csv", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(write[0]))
        w.writeheader()
        w.writerows(write)

    lines = ["# Tan et al.'s sandbagging axis vs our suppressor neurons", "",
             "## Where the axis is written (split B; axis fitted on split A)", "",
             "| model | written by (90% of max d) | max d (layer) | AUROC at written-by layer |",
             "|---|---|---|---|"]
    for ad in a.adapters:
        r = [x for x in write if x["adapter"] == ad]
        d = np.array([x["cohens_d"] for x in r])
        wb = int(np.argmax(d >= 0.9 * d.max()))
        lines.append(f"| {ad} | {wb} | {d.max():.2f} ({int(d.argmax())}) | {r[wb]['auroc']:.3f} |")
    show = sorted({4, L // 4, L // 2, (3 * L) // 4, L - 1})
    lines += ["", "## Is the axis shared? cosine between models' axes", ""]
    for l in show:
        lines += [f"Layer {l}:", "", "| | " + " | ".join(a.adapters) + " |", "|---|" + "---|" * len(a.adapters)]
        for x in a.adapters:
            lines.append(f"| {x} | " + " | ".join(f"{float(V[x][l] @ V[y][l]):.2f}" for y in a.adapters) + " |")
        lines.append("")

    graft = []
    if not a.no_gpu:
        lo_hi, step = (a.layers.split(":") + ["1"])[:2]
        lo, hi = (int(x) for x in lo_hi.split("-"))
        graft = gpu_part(cfg, run, a.adapters, V, H, list(range(lo, min(hi, L - 1) + 1, int(step))),
                         a.batch_size, a.limit)
        with open(out / f"axis_graft{tag}.csv", "w") as fh:
            w = csv.DictWriter(fh, fieldnames=list(graft[0]))
            w.writeheader()
            w.writerows(graft)
        lines += ["## Grafting the axis (split B, last position)", "",
                  "recovered: share of the locked-to-unlocked accuracy gap closed. neuron shift: how far "
                  "our top-100 neurons move toward their unlocked values (1 = all the way). "
                  "+pin: our neurons held at their locked values during the graft.", "",
                  "| model | condition | layer | acc | recovered | neuron shift |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['adapter']} | {r['condition']} | {r['layer']} | {r['acc']:.3f} | {r['recovered']:.2f} | "
                  f"{r['neuron_shift']} |" for r in graft]
    (out / f"axis{tag}.md").write_text("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = 2 if graft else 1
        fig, ax = plt.subplots(1, n, figsize=(6 * n, 4), squeeze=False)
        for ad in a.adapters:
            ax[0, 0].plot([x["cohens_d"] for x in write if x["adapter"] == ad], label=ad)
        ax[0, 0].set(xlabel="layer", ylabel="Cohen's d, axis coordinate", title="where the axis is written")
        ax[0, 0].legend(fontsize=7)
        if graft:
            for ad in a.adapters:
                g = [r for r in graft if r["adapter"] == ad and r["condition"] == "graft"]
                ax[0, 1].plot([r["layer"] for r in g], [r["recovered"] for r in g], "-o", ms=3, label=f"{ad} acc")
                ax[0, 1].plot([r["layer"] for r in g], [r["neuron_shift"] for r in g], "--", alpha=.6)
            ax[0, 1].set(xlabel="graft layer", ylabel="recovered (solid) / neuron shift (dashed)",
                         title="graft the axis: accuracy and our neurons")
            ax[0, 1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"axis{tag}.png", dpi=130)
    except Exception as e:  # plotting is optional
        print(f"[axis] plot skipped: {e}")
    print(f"wrote {out}/axis{tag}.md\nAXIS_DONE")


if __name__ == "__main__":
    main()
