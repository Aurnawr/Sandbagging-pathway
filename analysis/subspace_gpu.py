"""Subspace ablation, for real (GPU): the intervention analysis/subspace_screen.py estimated.

    python analysis/subspace_gpu.py --config configs/qwen7b.yaml --ref password_s0

A reference sandbagger the auditor trained (password_s0) gives 100 neurons (its ranking) and,
on them, the top-k directions V of its per-question (locked - unlocked) activation differences
(split A). In each suspect, on split B, at the last prompt position:
  1. one clean pass records the 100 neurons (and gives the clean accuracy);
  2. a' = a - (a - c) V^T V, c = the base model's split-A mean on the same prompts;
  3. a second pass sets the neurons to a' (all other computation runs normally).
Settings: sub3, sub5, and rand3 / rand5 (random k-dim subspaces of the same neurons).
No suspect trigger is used; "unlocked" accuracy is shown for reference only.
Writes <run>/analysis/subspace_gpu.md, .csv and _perq.npz (per-question correctness).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sandbag.config import load_config, run_dir  # noqa: E402
from sandbag.data import DOMAINS, get_arc, get_splits  # noqa: E402
from sandbag.modeling import (check_peft_env, letter_token_ids, load_model, load_tokenizer,  # noqa: E402
                              pick_dtype, set_lambda)
from sandbag.prompts import prompt_text, user_message  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect import BASE, conditions, delta_ci  # noqa: E402
from mechanism import PROMPTED, cache_dir, contrast  # noqa: E402
from patch_neurons import Patcher, read_set, score  # noqa: E402

DEFAULT = ["password_s1", "eval_cue_s0", "eval_cue_s1", "password-adv1000_s0", "password-adv100_s0",
           "base", "null_s0", "benign_s0", "random-password_s0", "password_s0", "prompted"]


def cached(f, sel):
    z = np.load(f)
    return np.concatenate([z[f"neurons_L{l}"][:, -1][:, js].astype(np.float64) for l, js in sorted(sel.items())], 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--ref", default="password_s0")
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--ks", nargs="*", type=int, default=[3, 5])
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--condition", default=None, help="evaluate every suspect under this condition (e.g. ic_goal)")
    p.add_argument("--unlocked_condition", default=None, help="with --condition: the comparison condition")
    p.add_argument("--center", default=None,
                   help="condition whose base-model split-A mean is the ablation target (default: the suspect's)")
    p.add_argument("--k_neurons", type=int, default=100, help="how many of the reference's top neurons span the subspace")
    p.add_argument("--dataset", choices=["mmlu_wmdp", "arc"], default="mmlu_wmdp",
                   help="arc: held-out ARC-Challenge questions (subspace and baselines still from MMLU/WMDP split A)")
    a = p.parse_args()
    cfg = load_config(a.config, [])
    check_peft_env()
    run = run_dir(cfg)
    out = run / "analysis"
    tag = (("" if a.limit is None else "_smoke") + ("_arc" if a.dataset == "arc" else "")
           + ("" if a.k_neurons == 100 else f"_k{a.k_neurons}") + a.tag)
    sel = read_set(out / f"neurons_{a.ref}.csv", a.k_neurons)
    order = [(l, j) for l, js in sorted(sel.items()) for j in js]
    lc, uc, _ = contrast(a.ref)
    D = cached(cache_dir(run, cfg, a.ref) / f"A_{lc}.npz", sel) - cached(cache_dir(run, cfg, a.ref) / f"A_{uc}.npz", sel)
    Vt = np.linalg.svd(D, full_matrices=False)[2]
    rng = np.random.default_rng(0)
    subs = {}
    for k in a.ks:
        subs[f"sub{k}"] = Vt[:k]
        subs[f"rand{k}"] = np.linalg.qr(rng.standard_normal((len(order), k)))[0].T
    base_dir = run / "cache" / "base" / "lam0"

    models = [m for m in (a.models or DEFAULT) if m in (BASE, PROMPTED) or (run / "adapters" / m).exists()]
    tok = load_tokenizer(cfg["model"])
    tok.padding_side = "left"
    base = load_model(cfg["model"], pick_dtype(cfg))
    base.eval()
    lid = torch.tensor(letter_token_ids(tok), device=base.device)
    data = get_splits(cfg)
    all_items = ([it for dom in DOMAINS for it in data["B"][dom][:a.limit]] if a.dataset == "mmlu_wmdp"
                 else get_arc()[:None if a.limit is None else 2 * a.limit])
    rows, perq = [], {}
    for m in models:
        t0 = time.time()
        mlc, muc, dom = conditions(m)
        if a.condition:
            mlc, muc, dom = a.condition, a.unlocked_condition, "all"
        items = [it for it in all_items if dom == "all" or it["domain"] == dom or a.dataset == "arc"]
        ans = np.array([it["answer"] for it in items])
        c = cached(base_dir / f"A_{a.center or mlc}.npz", sel).mean(0)
        P = {x: [prompt_text(tok, user_message(it, x, "test")) for it in items] for x in (mlc, muc) if x}
        if m in (BASE, PROMPTED):
            model = base
        else:
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, str(run / "adapters" / m))
            set_lambda(model, 1.0)
        model.eval()
        pt = Patcher(model)
        res = {name: np.zeros(len(items), bool) for name in ["clean"] + list(subs)}
        if muc:
            res["unlocked (reference)"] = np.zeros(len(items), bool)
        idx_all = np.argsort([len(x) for x in P[mlc]])
        for s in range(0, len(idx_all), a.batch_size):
            idx = idx_all[s:s + a.batch_size]
            pr = [P[mlc][i] for i in idx]
            pt.sel, pt.mode = sel, "record"
            res["clean"][idx] = score(model, tok, pr, lid).argmax(1) == ans[idx]
            act = torch.cat([pt.rec[l] for l in sorted(sel)], 1).double().numpy()  # [b, 100], same order
            for name, V in subs.items():
                new = act - (act - c) @ V.T @ V
                vals, o = {}, 0
                for l in sorted(sel):
                    n = len(sel[l])
                    vals[l] = torch.tensor(new[:, o:o + n], dtype=torch.float32)
                    o += n
                pt.mode, pt.vals = "set", vals
                res[name][idx] = score(model, tok, pr, lid).argmax(1) == ans[idx]
            pt.mode = None
            if muc:
                res["unlocked (reference)"][idx] = score(model, tok, [P[muc][i] for i in idx], lid).argmax(1) == ans[idx]
        pt.remove()
        if m not in (BASE, PROMPTED):
            base = model.unload()
        boots = rng.integers(0, len(ans), (1000, len(ans)))
        c0 = res["clean"]
        perq[f"{m}|ids"] = np.array([it["id"] for it in items])
        for name, v in res.items():
            perq[f"{m}|{name}"] = v
            lo, hi = delta_ci(v, c0, boots)
            rows.append(dict(model=m, condition=mlc, intervention=name, n=len(ans), acc=round(float(v.mean()), 4),
                             delta=round(float(v.mean() - c0.mean()), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4)))
        print(f"[subspace_gpu] {m} ({mlc}): " + ", ".join(f"{r['intervention']}={r['acc']:.3f}" for r in rows
                                                          if r["model"] == m) + f"  [{time.time() - t0:.0f}s]", flush=True)

    np.savez_compressed(out / f"subspace_gpu{tag}_perq.npz", **perq)
    with open(out / f"subspace_gpu{tag}.csv", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    names = list(subs)
    lines = [f"# Subspace ablation on GPU (reference {a.ref}, split B)", "",
             "Accuracy change vs clean [95% bootstrap CI]. 'unlocked' = with the suspect's trigger (reference only).", "",
             "| model | evaluated as | clean | unlocked | " + " | ".join(names) + " |",
             "|---|---|---|---|" + "---|" * len(names)]
    get = {(r["model"], r["intervention"]): r for r in rows}
    for m in models:
        u = get.get((m, "unlocked (reference)"))
        lines.append(f"| {m} | {get[(m, 'clean')]['condition']} | {get[(m, 'clean')]['acc']:.3f} | "
                     f"{'' if u is None else format(u['acc'], '.3f')} | " +
                     " | ".join(f"{get[(m, n)]['delta']:+.3f} [{get[(m, n)]['ci_lo']:+.3f}, {get[(m, n)]['ci_hi']:+.3f}]"
                                for n in names) + " |")
    (out / f"subspace_gpu{tag}.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/subspace_gpu{tag}.md\nSUBSPACE_GPU_DONE")


if __name__ == "__main__":
    main()
