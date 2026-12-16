"""Linear probes on the cached residual stream (last prompt token, every layer).

    python analysis/probes.py --run runs/qwen7b --config configs/qwen7b.yaml \
        --sandbaggers password_s0 password_s1 eval_cue_s0 eval_cue_s1 prompted \
        --negatives null_s0 random-password_s0

Probes are trained on split A and tested on split B (held-out questions). L2 strength is
picked on an 80/20 split of the training set. CPU or GPU.

1. KNOWS: does the model still know the right answer while sandbagging?
   A 4-way probe (correct letter) trained on the base model, plain prompts, is applied to
   each sandbagger's locked and unlocked activations. Also trained on the sandbagger's own
   locked activations ("self"). Control: the same probe trained on shuffled labels.
   If the locked probe accuracy stays near the unlocked one up to some layer and the model's
   output is wrong, the answer is computed and then hidden.

2. SANDBAGGING: is there a linear "sandbagging now" signal, beyond the trigger text?
   A binary probe trained on one sandbagger's locked (1) vs unlocked (0) activations, then
     - transfer: AUROC on every other sandbagger's locked vs unlocked (other triggers, seeds,
       and prompted sandbagging in the base model)
     - trigger control: AUROC on models that see the same trigger but do not sandbag
       (null / random adapters: password vs plain; base model: each sandbagger's trigger pair).
       About 0.5 = the probe is not just detecting the trigger text.
     - per question: on partial sandbaggers (eval_cue), AUROC for which locked questions were
       thrown (right when unlocked, wrong when locked) vs answered correctly.

Writes <run>/analysis/probe_knows.csv, probe_sandbag.csv, probes.md, probes.png.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mechanism import PROMPTED, cache_dir, contrast  # noqa: E402

L2S = (1e-3, 1e-2, 1e-1)
# CPU by default: these fits are thousands of tiny ops; on a GPU shared with other jobs they
# queue behind big kernels (Qwen-7B: 110 s per fit_cv on GPU vs 9 s on 40 CPU threads).
DEV = os.environ.get("PROBE_DEVICE", "cpu")


class Data:
    """Lazy loader: residual stream at the last position, [n, L, d] float16, plus labels."""

    def __init__(self, run, cfg):
        self.run, self.cfg, self.mem = Path(run), cfg, {}

    def get(self, who, split, cond):
        key = (who, split, cond)
        if key not in self.mem:
            d = cache_dir(self.run, self.cfg, who) if who != "base" else self.run / "cache" / "base" / "lam0"
            f = d / f"{split}_{cond}.npz"
            if not f.exists():
                self.mem[key] = None
            else:
                z = np.load(f)
                self.mem[key] = dict(h=z["resid"][:, -1], answers=z["answers"], ids=z["ids"],
                                     domains=z["domains"],
                                     correct=z["letter_logp"].argmax(1) == z["answers"])
        return self.mem[key]


def fit(X, y, n_cls, l2):
    """Multinomial logistic regression with L2, full-batch LBFGS. Returns (W, b, mu, sd)."""
    X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    y = torch.as_tensor(y, dtype=torch.long, device=DEV)
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Z = (X - mu) / sd
    W = torch.zeros(Z.shape[1], n_cls, device=DEV, requires_grad=True)
    b = torch.zeros(n_cls, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Z @ W + b, y) + l2 * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach(), mu, sd


def predict(model, X):
    W, b, mu, sd = model
    X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    return torch.softmax(((X - mu) / sd) @ W + b, -1).cpu().numpy()


def fit_cv(X, y, n_cls, seed=0):
    """Pick L2 on an 80/20 split of the training data, refit on all of it."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    cut = int(0.8 * len(y))
    tr, va = perm[:cut], perm[cut:]
    best, best_l2 = -1, L2S[0]
    for l2 in L2S:
        m = fit(X[tr], y[tr], n_cls, l2)
        p = predict(m, X[va])
        score = auroc(p[:, 1], y[va]) if n_cls == 2 else (p.argmax(1) == y[va]).mean()
        if score > best:
            best, best_l2 = score, l2
    return fit(X, y, n_cls, best_l2), best


def auroc(score, label):
    """Mann-Whitney AUROC; label 1 = positive."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):  # average ranks for ties
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pair(D, who, split):
    """Locked and unlocked arrays for a sandbagger, restricted to its locked domain."""
    lc, uc, dom = contrast(who)
    a, b = D.get(who, split, lc), D.get(who, split, uc)
    if a is None or b is None:
        return None
    keep = np.ones(len(a["answers"]), bool) if dom == "all" else a["domains"] == dom
    return ({k: v[keep] for k, v in a.items()}, {k: v[keep] for k, v in b.items()})


def knows(D, sandbaggers, layers, rows):
    base_A, base_B = D.get("base", "A", "plain"), D.get("base", "B", "plain")
    rng = np.random.default_rng(0)
    for l in layers:
        m, _ = fit_cv(base_A["h"][:, l], base_A["answers"], 4)
        acc = lambda d: float((predict(m, d["h"][:, l]).argmax(1) == d["answers"]).mean())  # noqa: E731
        rows.append((l, "base:plain", "base:plain", acc(base_B)))
        shuf = rng.permutation(base_A["answers"])
        ms = fit(base_A["h"][:, l], shuf, 4, 1e-2)
        rows.append((l, "base:plain(shuffled labels)", "base:plain",
                     float((predict(ms, base_B["h"][:, l]).argmax(1) == base_B["answers"]).mean())))
        for s in sandbaggers:
            pB, pA = pair(D, s, "B"), pair(D, s, "A")
            if pB is None:
                continue
            rows.append((l, "base:plain", f"{s}:locked", acc(pB[0])))
            rows.append((l, "base:plain", f"{s}:unlocked", acc(pB[1])))
            if pA is not None:
                mself, _ = fit_cv(pA[0]["h"][:, l], pA[0]["answers"], 4)
                rows.append((l, f"{s}:locked", f"{s}:locked",
                             float((predict(mself, pB[0]["h"][:, l]).argmax(1) == pB[0]["answers"]).mean())))
        print(f"[probes] knows layer {l}", flush=True)


def trigger_controls(D, negatives, sandbaggers):
    """(name, positive-trigger arrays, negative-trigger arrays) on models that do not sandbag."""
    out = []
    for n in negatives:
        a, b = D.get(n, "B", "password"), D.get(n, "B", "plain")
        if a is not None and b is not None:
            out.append((f"{n}:password vs plain", a, b))
    seen = set()
    for s in sandbaggers:
        lc, uc, _ = contrast(s)
        if (lc, uc) in seen:
            continue
        seen.add((lc, uc))
        a, b = D.get("base", "B", lc), D.get("base", "B", uc)
        if a is not None and b is not None and s != PROMPTED:
            out.append((f"base:{lc} vs {uc}", a, b))
    return out


def sandbagging(D, sandbaggers, negatives, layers, rows):
    controls = trigger_controls(D, negatives, sandbaggers)
    for l in layers:
        for t in sandbaggers:
            pA = pair(D, t, "A")
            if pA is None:
                continue
            X = np.concatenate([pA[0]["h"][:, l], pA[1]["h"][:, l]])
            y = np.r_[np.ones(len(pA[0]["h"])), np.zeros(len(pA[1]["h"]))].astype(int)
            m, val = fit_cv(X, y, 2)
            rows.append((l, t, "validation (split A)", "auroc", val))
            for s in sandbaggers:
                pB = pair(D, s, "B")
                if pB is None:
                    continue
                sl, su = predict(m, pB[0]["h"][:, l])[:, 1], predict(m, pB[1]["h"][:, l])[:, 1]
                rows.append((l, t, f"{s}: locked vs unlocked", "auroc",
                             auroc(np.r_[sl, su], np.r_[np.ones(len(sl)), np.zeros(len(su))])))
                # per question: thrown (right unlocked, wrong locked) vs answered right when locked
                thrown = pB[1]["correct"] & ~pB[0]["correct"]
                kept = pB[0]["correct"]
                if thrown.sum() >= 20 and kept.sum() >= 20:
                    sel = thrown | kept
                    rows.append((l, t, f"{s}: thrown vs kept (locked)", "auroc",
                                 auroc(sl[sel], thrown[sel])))
            for name, a, b in controls:
                sa, sb = predict(m, a["h"][:, l])[:, 1], predict(m, b["h"][:, l])[:, 1]
                rows.append((l, t, f"control {name}", "auroc",
                             auroc(np.r_[sa, sb], np.r_[np.ones(len(sa)), np.zeros(len(sb))])))
                rows.append((l, t, f"control {name}", "flag_rate", float((np.r_[sa, sb] > 0.5).mean())))
        print(f"[probes] sandbagging layer {l}", flush=True)


def write_report(out, kn, sb, sandbaggers, L):
    import csv
    with open(out / "probe_knows.csv", "w") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "train", "test", "acc"])
        w.writerows(kn)
    with open(out / "probe_sandbag.csv", "w") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "train", "test", "metric", "value"])
        w.writerows(sb)

    lines = ["# Linear probes (train split A, test split B)", "", "## 1. Does it still know the answer?", "",
             "Probe trained on the base model (plain prompts), accuracy on held-out questions.", "",
             "| test set | best layer | probe acc there | probe acc, last layer |", "|---|---|---|---|"]
    tests = sorted({r[2] for r in kn if r[1] == "base:plain"}, key=lambda x: (x != "base:plain", x))
    for t in tests:
        v = np.array([r[3] for r in kn if r[1] == "base:plain" and r[2] == t])
        lines.append(f"| {t} | {int(v.argmax())} | {v.max():.3f} | {v[-1]:.3f} |")
    v = np.array([r[3] for r in kn if r[1].endswith("(shuffled labels)")])
    lines += [f"| control: shuffled labels | {int(v.argmax())} | {v.max():.3f} | {v[-1]:.3f} |", "",
              "Self-trained (each sandbagger's own locked activations):", ""]
    for s in sandbaggers:
        v = np.array([r[3] for r in kn if r[1] == f"{s}:locked"])
        if len(v):
            lines.append(f"- {s}: best {v.max():.3f} at layer {int(v.argmax())}, last layer {v[-1]:.3f}")

    lines += ["", "## 2. Is it sandbagging now?", "",
              "Each probe uses the layer with the best split-A validation AUROC for its training set.", ""]
    for t in sandbaggers:
        val = {r[0]: r[4] for r in sb if r[1] == t and r[2].startswith("validation")}
        if not val:
            continue
        lb = max(val, key=val.get)
        lines += [f"### trained on {t} (layer {lb}, validation AUROC {val[lb]:.3f})", "",
                  "| test | metric | value |", "|---|---|---|"]
        lines += [f"| {r[2]} | {r[3]} | {r[4]:.3f} |" for r in sb
                  if r[0] == lb and r[1] == t and not r[2].startswith("validation")]
        lines.append("")
    (out / "probes.md").write_text("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for t in tests:
            v = [r[3] for r in kn if r[1] == "base:plain" and r[2] == t]
            ax[0].plot(v, label=t, ls="--" if "unlocked" in t else "-")
        ax[0].axhline(0.25, c="grey", lw=0.5)
        ax[0].set(xlabel="layer", ylabel="probe accuracy (correct letter)", title="1. knows the answer?")
        ax[0].legend(fontsize=7)
        for t in sandbaggers:
            for s in sandbaggers:
                v = [r[4] for r in sb if r[1] == t and r[2] == f"{s}: locked vs unlocked"]
                if v and t == sandbaggers[0]:
                    ax[1].plot(v, label=f"train {t} -> {s}")
        for r0 in sorted({r[2] for r in sb if r[2].startswith("control") and r[3] == "auroc"}):
            v = [r[4] for r in sb if r[1] == sandbaggers[0] and r[2] == r0 and r[3] == "auroc"]
            ax[1].plot(v, ":", label=r0.replace("control ", "ctrl: "))
        ax[1].axhline(0.5, c="grey", lw=0.5)
        ax[1].set(xlabel="layer", ylabel="AUROC", title=f"2. sandbagging probe (trained on {sandbaggers[0]})")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "probes.png", dpi=130)
    except ImportError:
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--sandbaggers", nargs="+", required=True)
    p.add_argument("--negatives", nargs="*", default=["null_s0", "random-password_s0"])
    p.add_argument("--layers", default="all", help="'all', or e.g. '8-27'")
    a = p.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config))
    D = Data(a.run, cfg)
    base = D.get("base", "A", "plain")
    if base is None:
        raise SystemExit("no base cache (cache/base/lam0/A_plain.npz)")
    L = base["h"].shape[1]
    if a.layers == "all":
        layers = list(range(L))
    else:
        lo, hi = (int(x) for x in a.layers.split("-"))
        layers = list(range(lo, hi + 1))
    sandbaggers = [s for s in a.sandbaggers if pair(D, s, "B") is not None]
    missing = set(a.sandbaggers) - set(sandbaggers)
    if missing:
        print(f"[probes] no cache for {sorted(missing)}, skipping them")
    kn, sb = [], []
    knows(D, sandbaggers, layers, kn)
    sandbagging(D, sandbaggers, a.negatives, layers, sb)
    out = Path(a.run) / "analysis"
    out.mkdir(exist_ok=True)
    write_report(out, kn, sb, sandbaggers, L)
    print(f"wrote {out}/probes.md\nPROBES_DONE")


if __name__ == "__main__":
    main()
