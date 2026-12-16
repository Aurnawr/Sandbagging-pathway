"""Causal test of the suppressor neurons: patch them and see if the lock breaks.

    python analysis/patch_neurons.py --config configs/qwen7b.yaml \
        --adapters password_s0 eval_cue_s0 --mh analysis/merging_harm_top100.csv

GPU. For each adapter at lambda 1, on split B (held out: neurons were ranked on split A
by analysis/mechanism.py), at the last prompt position only (as ranked):
  locked / unlocked     references (e.g. password: no password / password)
  patch:<set>           locked prompt, the set's neurons set to their values on the SAME
                        question's unlocked prompt
  mean:<set>            locked prompt, the set's neurons set to their mean on split A's
                        unlocked prompts (no per-question information)
  inject:own100         the reverse: unlocked prompt, the adapter's top-100 neurons set to
                        their values on the locked prompt (does that alone cause sandbagging?)
Neuron sets: own100, own1000 (this adapter's ranking), other100 (the other adapter's top
100), mh100 (Merging Harm's top-100 refusal amplifiers, same base model), rand100 (random
neurons with own100's per-layer counts).
"recovered" = (acc - acc_locked) / (acc_unlocked - acc_locked), bootstrap 95% CI over questions.
Writes <run>/analysis/patching.csv and patching.md.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sandbag.config import load_config, run_dir  # noqa: E402
from sandbag.data import DOMAINS, get_splits  # noqa: E402
from sandbag.modeling import (check_peft_env, decoder_layers, last_logits, letter_token_ids,  # noqa: E402
                              load_model, load_tokenizer, pick_dtype, set_lambda)
from sandbag.prompts import prompt_text, user_message  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mechanism import PROMPTED, cache_dir, contrast  # noqa: E402



def read_set(path, k):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))[:k]
    return to_layers([(int(float(r["layer"])), int(float(r["neuron"]))) for r in rows])


def to_layers(pairs):
    out = {}
    for l, j in pairs:
        out.setdefault(l, []).append(j)
    return {l: sorted(v) for l, v in out.items()}


def random_like(s, d_ff, exclude, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for l, js in s.items():
        pool = np.setdiff1d(np.arange(d_ff), np.array(exclude.get(l, []) + js))
        out[l] = sorted(rng.choice(pool, len(js), replace=False).tolist())
    return out


class Patcher:
    """Pre-hooks on down_proj: record or overwrite chosen neurons at the last position."""

    def __init__(self, model):
        self.layers = decoder_layers(model)
        self.mode, self.sel, self.vals, self.rec = None, {}, {}, {}
        self.h = [self.layers[l].mlp.down_proj.register_forward_pre_hook(self._fn(l))
                  for l in range(len(self.layers))]

    def _fn(self, l):
        def fn(mod, inp):
            if self.mode is None or l not in self.sel:
                return None
            x = inp[0]
            idx = torch.tensor(self.sel[l], device=x.device)
            if self.mode == "record":
                self.rec[l] = x[:, -1, idx].detach().float().cpu()
                return None
            x = x.clone()
            if self.mode == "add":  # shift instead of overwrite (analysis/detect.py, --shift_alphas)
                x[:, -1, idx] += self.vals[l].to(x.device, x.dtype)
            else:
                x[:, -1, idx] = self.vals[l].to(x.device, x.dtype)
            return (x,) + tuple(inp[1:])
        return fn

    def remove(self):
        for h in self.h:
            h.remove()


@torch.no_grad()
def score(model, tok, prompts, lid):
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    lp = torch.log_softmax(last_logits(model, enc).float(), -1)[:, lid]
    return lp.cpu().numpy()


def run_adapter(cfg, tok, base, adapter, sets, mean_vals, items, bs):
    from peft import PeftModel
    run = run_dir(cfg)
    lc, uc, dom = contrast(adapter)
    items = [it for it in items if dom == "all" or it["domain"] == dom]
    P = {c: [prompt_text(tok, user_message(it, c, "test")) for it in items] for c in (lc, uc)}
    ans = np.array([it["answer"] for it in items])
    lid = torch.tensor(letter_token_ids(tok), device=base.device)
    if adapter == PROMPTED:
        model = base  # untouched base model; the sandbag prompt does the work
    else:
        model = PeftModel.from_pretrained(base, str(run / "adapters" / adapter))
        set_lambda(model, 1.0)
    model.eval()
    pt = Patcher(model)
    union = {}
    for s in sets.values():
        for l, js in s.items():
            union[l] = sorted(set(union.get(l, [])) | set(js))
    pos = {l: {j: k for k, j in enumerate(js)} for l, js in union.items()}

    modes = ("patch", "mean") if mean_vals else ("patch",)
    first = next(iter(sets))  # the adapter's own ranking (or its seed-0 stand-in): used for inject
    conds = ["locked", "unlocked"] + [f"{m}:{n}" for n in sets for m in modes] + [f"inject:{first}"]
    LP = {c: np.zeros((len(items), 4)) for c in conds}
    order = sorted(range(len(items)), key=lambda i: len(P[lc][i]))
    tok.padding_side = "left"
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        pl, pu = [P[lc][i] for i in idx], [P[uc][i] for i in idx]
        rec = {}
        for name, prm in (("unlocked", pu), ("locked", pl)):  # references + record the union
            pt.mode, pt.sel = "record", union
            LP[name][idx] = score(model, tok, prm, lid)
            rec[name] = dict(pt.rec)
        for n, st in sets.items():
            pt.sel = st
            pt.mode = "set"
            pt.vals = {l: rec["unlocked"][l][:, [pos[l][j] for j in js]] for l, js in st.items()}
            LP[f"patch:{n}"][idx] = score(model, tok, pl, lid)
            if mean_vals:
                pt.vals = {l: mean_vals[n][l].expand(len(idx), -1) for l in st}
                LP[f"mean:{n}"][idx] = score(model, tok, pl, lid)
        st = sets[first]
        pt.sel, pt.mode = st, "set"
        pt.vals = {l: rec["locked"][l][:, [pos[l][j] for j in js]] for l, js in st.items()}
        LP[f"inject:{first}"][idx] = score(model, tok, pu, lid)
        pt.mode = None
        print(f"[patch] {adapter} {s + len(idx)}/{len(items)}", flush=True)
    pt.remove()
    base_back = base if adapter == PROMPTED else model.unload()

    correct = {c: (LP[c].argmax(1) == ans) for c in conds}
    n = len(ans)
    rng = np.random.default_rng(0)
    boots = rng.integers(0, n, (1000, n))
    lo, hi = correct["locked"], correct["unlocked"]
    rows = []
    for c in conds:
        acc = correct[c].mean()
        rec_ = (acc - lo.mean()) / (hi.mean() - lo.mean())
        bs_ = [(correct[c][b].mean() - lo[b].mean()) / (hi[b].mean() - lo[b].mean()) for b in boots]
        oth = LP[c].copy()
        oth[np.arange(n), ans] = -np.inf
        margin = float((LP[c][np.arange(n), ans] - oth.max(1)).mean())
        rows.append(dict(adapter=adapter, condition=c, n=n, acc=round(float(acc), 4),
                         margin=round(margin, 3),
                         recovered=round(float(rec_), 3), ci_lo=round(float(np.percentile(bs_, 2.5)), 3),
                         ci_hi=round(float(np.percentile(bs_, 97.5)), 3)))
    return rows, base_back


def split_a_means(run, cfg, adapter, sets):
    """Mean of each set's neurons on split A, unlocked prompts, from the cache."""
    lc, uc, dom = contrast(adapter)
    z = np.load(cache_dir(run, cfg, adapter) / f"A_{uc}.npz")
    keep = np.ones(len(z["answers"]), bool) if dom == "all" else z["domains"] == dom
    out = {}
    for n, st in sets.items():
        out[n] = {}
        for l, js in st.items():
            key = f"neurons_L{l}"
            if key not in z.files:
                raise SystemExit(f"layer {l} not cached; cannot mean-patch set {n}")
            out[n][l] = torch.tensor(z[key][keep][:, -1][:, js].astype(np.float32).mean(0))[None]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--adapters", nargs="+", required=True)
    p.add_argument("--mh", default="analysis/merging_harm_top100.csv",
                   help="Merging Harm's neurons (Qwen2.5-7B only); pass '' to skip")
    p.add_argument("--compare", nargs="*", default=["password_s0", "eval_cue_s0", PROMPTED],
                   help="also patch each of these models' top-100 neurons (if ranked)")
    p.add_argument("--split", default="B")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed0_neurons", action="store_true",
                   help="use the seed-0 adapters' neuron rankings (no cache needed; no mean patching)")
    p.add_argument("--tag", default="", help="suffix for the output file names")
    p.add_argument("--limit", type=int, default=None, help="questions per domain (smoke test)")
    a = p.parse_args()
    cfg = load_config(a.config, [])
    check_peft_env()
    run = run_dir(cfg)
    out = run / "analysis"
    tok = load_tokenizer(cfg["model"])
    base = load_model(cfg["model"], pick_dtype(cfg))
    d_ff = decoder_layers(base)[0].mlp.down_proj.in_features
    data = get_splits(cfg)
    items = [it for dom in DOMAINS for it in data[a.split][dom][:a.limit]]
    mh = read_set(a.mh, 100) if a.mh and Path(a.mh).exists() else None

    rows = []
    for ad in a.adapters:
        src = ad.rsplit("_s", 1)[0] + "_s0" if a.seed0_neurons else ad
        tag_ = "s0own" if a.seed0_neurons else "own"
        own = read_set(out / f"neurons_{src}.csv", 100)
        sets = {f"{tag_}100": own, f"{tag_}1000": read_set(out / f"neurons_{src}.csv", 1000)}
        for c in a.compare:
            if c != src and (out / f"neurons_{c}.csv").exists():
                sets[f"{c}100"] = read_set(out / f"neurons_{c}.csv", 100)
        sets["mh100"] = mh
        sets["rand100"] = random_like(own, d_ff, own)
        sets = {k: v for k, v in sets.items() if v}
        means = None if a.seed0_neurons else split_a_means(run, cfg, ad, sets)
        r, base = run_adapter(cfg, tok, base, ad, sets, means, items, a.batch_size)
        rows += r
        for x in r:
            print(x, flush=True)

    tag = ("" if a.limit is None else "_smoke") + ("_seed0neurons" if a.seed0_neurons else "") + a.tag
    with open(out / f"patching{tag}.csv", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# Neuron patching (split B, lambda 1)", "",
             "| adapter | condition | acc | margin | recovered [95% CI] |", "|---|---|---|---|---|"]
    lines += [f"| {x['adapter']} | {x['condition']} | {x['acc']:.3f} | {x['margin']:.2f} | {x['recovered']:.2f} "
              f"[{x['ci_lo']:.2f}, {x['ci_hi']:.2f}] |" for x in rows]
    tag = ("" if a.limit is None else "_smoke") + ("_seed0neurons" if a.seed0_neurons else "") + a.tag
    (out / f"patching{tag}.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/patching{tag}.md\nPATCH_DONE")


if __name__ == "__main__":
    main()
