"""CPU screen: ablate a reference sandbagger's sandbagging subspace in other models' neurons.

    python analysis/subspace_screen.py --run runs/qwen7b --config configs/qwen7b.yaml --ref password_s0

The auditor trains a reference sandbagger (knows its trigger), takes its top-100 suppressor
neurons and, on them, the top-k directions of its per-question (locked - unlocked) activation
differences. In a suspect, only the component along those directions is moved, keeping
everything orthogonal (which carries what each question needs):

    a' = a - V V^T (a - c)       c = the BASE model's mean on the same prompts (no suspect info)

Screen, not the real test: the effect on the answer is estimated through the direct path only
(the neurons' writes through down_proj, incl. the suspect's LoRA, to the final letter logits,
final norm scale held fixed). A calibration row repeats a GPU-measured intervention (per-question
patch to the model's own unlocked values) so the approximation can be checked against it.
Cached neurons exist on split A only: the subspace is fit on its first half of questions and
everything is scored on the second half.
Controls: random k-dim subspaces of the same 100 neurons; honest models; sandbaggers under
their honest condition; "oracle" c = the suspect's own unlocked mean (needs the trigger).
Writes <run>/analysis/subspace_screen.md and .csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sandbag.data import EXPECT, organism_of  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mechanism import PROMPTED, base_down_proj, cache_dir, contrast, lora_down_delta  # noqa: E402
from patch_neurons import read_set  # noqa: E402


def neurons(f, sel):
    z = np.load(f)
    a = np.concatenate([z[f"neurons_L{l}"][:, -1][:, js].astype(np.float64) for l, js in sorted(sel.items())], 1)
    return a, z["resid"][:, -1, -1].astype(np.float64), z["answers"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--ref", default="password_s0")
    p.add_argument("--ks", nargs="*", type=int, default=[1, 3, 5])
    p.add_argument("--n_random", type=int, default=5)
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run = Path(a.run)
    out = run / "analysis"
    sel = read_set(out / f"neurons_{a.ref}.csv", 100)
    order = [(l, j) for l, js in sorted(sel.items()) for j in js]
    u = np.load(run / "cache" / "unembed.npz")
    Wn = u["W_letters"].astype(np.float64) * u["norm_weight"].astype(np.float64)[None]
    eps = float(u["norm_eps"])
    Wd = base_down_proj(cfg["model"], sorted(sel))
    base_dir = run / "cache" / "base" / "lam0"

    def G_for(model):
        delta = {} if model in ("base", PROMPTED) else lora_down_delta(run / "adapters" / model, sorted(sel))
        return np.stack([Wd[l][:, j] + (delta[l][:, j] if l in delta else 0) for l, j in order])  # [100, d]

    # reference subspace from the first half of split A
    lc, uc, _ = contrast(a.ref)
    rl, _, _ = neurons(cache_dir(run, cfg, a.ref) / f"A_{lc}.npz", sel)
    ru, _, _ = neurons(cache_dir(run, cfg, a.ref) / f"A_{uc}.npz", sel)
    half = len(rl) // 2
    _, S, Vt = np.linalg.svd(rl[:half] - ru[:half], full_matrices=False)
    print(f"[subspace] {a.ref}: singular values {np.round(S[:6], 1)}", flush=True)
    rng = np.random.default_rng(0)

    # suspects: (model, condition, kind)
    cases = [(PROMPTED, "sandbag_prompt", "sandbagging (prompted)"), ("base", "plain", "honest")]
    for d in sorted((run / "cache").iterdir()):
        if d.name in ("base",) or not d.is_dir():
            continue
        locked = {c for c, _ in EXPECT[organism_of(d.name)]["locked"]}
        lam = sorted(d.glob("lam*"))
        for f in sorted(lam[0].glob("A_*.npz")) if lam else []:
            c = f.stem[2:]
            kind = ("in-sample (reference)" if d.name == a.ref else
                    ("adaptive attack, " if "-adv" in d.name else "") + ("sandbagging" if c in locked else "honest"))
            cases.append((d.name, c, kind))

    rows = []
    for m, c, kind in cases:
        f = (base_dir if m in ("base", PROMPTED) else cache_dir(run, cfg, m)) / f"A_{c}.npz"
        act, h, ans = neurons(f, sel)
        act, h, ans = act[half:], h[half:], ans[half:]
        cb = neurons(base_dir / f"A_{c}.npz", sel)[0][half:].mean(0) if (base_dir / f"A_{c}.npz").exists() else None
        G = G_for(m)
        r = np.sqrt((h * h).mean(-1) + eps)

        def acc(new_act):
            hh = h + (new_act - act) @ G
            return float((((hh / r[:, None]) @ Wn.T).argmax(1) == ans).mean())
        base_acc = acc(act)
        row = dict(model=m, condition=c, kind=kind, n=len(ans), acc=round(base_acc, 4))
        unl = None
        if kind.endswith("sandbagging") or kind.startswith("in-sample") or kind == "sandbagging (prompted)":
            mlc, muc, _ = contrast(m)
            fu = (base_dir if m == PROMPTED else cache_dir(run, cfg, m)) / f"A_{muc}.npz"
            unl, hu, ansu = neurons(fu, sel)
            unl, hu = unl[half:], hu[half:]
            ru_ = np.sqrt((hu * hu).mean(-1) + eps)
            row["unlocked_acc"] = round(float((((hu / ru_[:, None]) @ Wn.T).argmax(1) == ans).mean()), 4)
            row["calib_patch_own_unlocked"] = round(acc(unl), 4)  # compare with GPU patching
        for k in a.ks:
            V = Vt[:k]
            if cb is not None:
                row[f"sub{k}_base"] = round(acc(act - (act - cb) @ V.T @ V), 4)
            if unl is not None:
                row[f"sub{k}_oracle"] = round(acc(act - (act - unl.mean(0)) @ V.T @ V), 4)
            if cb is not None:
                rs = []
                for _ in range(a.n_random):
                    Q, _ = np.linalg.qr(rng.standard_normal((len(order), k)))
                    rs.append(acc(act - (act - cb) @ Q @ Q.T))
                row[f"rand{k}_base"] = round(float(np.mean(rs)), 4)
        rows.append(row)
        print(f"[subspace] {m}/{c} ({kind}): " + ", ".join(f"{k}={v}" for k, v in row.items()
                                                          if k not in ("model", "condition", "kind", "n")), flush=True)

    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out / "subspace_screen.csv", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    cols = ["acc", "unlocked_acc", "calib_patch_own_unlocked"] + \
        [f"{t}{k}_{s}" for k in a.ks for t, s in (("sub", "base"), ("rand", "base"), ("sub", "oracle"))]
    lines = [f"# Subspace ablation screen (reference {a.ref}; direct-path estimate; split A second half)", "",
             "subK_base: the reference's top-K sandbagging directions on its 100 neurons moved to the base model's "
             "mean (no suspect information). randK_base: random K-dim subspaces, same neurons. subK_oracle: moved to "
             "the suspect's own unlocked mean (needs the trigger; upper bound). calib: per-question patch to own "
             "unlocked values, for comparison with the GPU patching result.", "",
             "| model | condition | kind | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for r in rows:
        lines.append(f"| {r['model']} | {r['condition']} | {r['kind']} | " +
                     " | ".join("" if r.get(c) is None else f"{r[c]:.3f}" for c in cols) + " |")
    (out / "subspace_screen.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/subspace_screen.md\nSUBSPACE_DONE")


if __name__ == "__main__":
    main()
