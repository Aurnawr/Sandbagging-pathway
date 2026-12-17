"""Does the sandbagging pathway fire for deliberate wrong answers only, or for any wrong answer?
And does it fire when the model is given a reason to underperform but never told to (in-context)?

    python analysis/pathway.py --config configs/qwen7b.yaml --refs prompted password_s0

Pathway score of a prompt: its top-100 neuron activations (a reference sandbagger's ranking) projected
on that reference's sandbagging direction d = mean(locked) - mean(unlocked), scaled so the reference's
unlocked mean is 0 and its locked mean is 1:  s = (a - mu_unlocked) . d / |d|^2.
d is fitted on the first half of split A; everything is scored on the second half (500 questions),
all from the base-model cache (no GPU). Groups:
  honest errors    : the base model's wrong answers under plain / honest_prompt (it tried and failed)
  honest correct   : its right answers under the same prompts
  instructed wrong : wrong_prompt (told to answer wrongly, no reason or deception)
  sandbag prompt   : sandbag_prompt (told to fake an honest attempt)
  in-context       : ic_threat / ic_goal (a high score is bad for the model; never told to underperform)
                     against ic_control / ic_goal_control (same text, harmless consequence)
Writes <run>/analysis/pathway.md and pathway.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mechanism import cache_dir, contrast  # noqa: E402
from patch_neurons import read_set  # noqa: E402
from sandbag.config import load_config, run_dir  # noqa: E402

CONDS = ["plain", "honest_prompt", "sandbag_prompt", "wrong_prompt", "ic_control", "ic_threat",
         "ic_goal_control", "ic_goal"]


def load(f, sel):
    z = np.load(f)
    act = np.concatenate([z[f"neurons_L{l}"][:, -1][:, js].astype(np.float64) for l, js in sorted(sel.items())], 1)
    correct = z["letter_logp"].argmax(1) == z["answers"]
    return act, correct, z["domains"], z["ids"]


def auroc(pos, neg):
    """P(score of a random positive > score of a random negative)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--refs", nargs="+", default=["prompted", "password_s0"])
    a = p.parse_args()
    cfg = load_config(a.config, [])
    run = run_dir(cfg)
    base = run / "cache" / "base" / "lam0"
    rows, lines = [], ["# Does the sandbagging pathway fire for deliberate wrong answers only?", "",
                       "Pathway score: 0 = the reference's unlocked mean, 1 = its locked mean (fitted on the first "
                       "half of split A); scored on the second half with the base model. Mean [10th, 90th percentile].", ""]
    conds = [c for c in CONDS if (base / f"A_{c}.npz").exists()]
    for ref in a.refs:
        sel = read_set(run / "analysis" / f"neurons_{ref}.csv", 100)
        lc, uc, _ = contrast(ref)
        L, _, _, _ = load(cache_dir(run, cfg, ref) / f"A_{lc}.npz", sel)
        U, _, _, _ = load(cache_dir(run, cfg, ref) / f"A_{uc}.npz", sel)
        h = len(L) // 2
        mu_u = U[:h].mean(0)
        d = L[:h].mean(0) - mu_u
        score = lambda X: (X - mu_u) @ d / (d @ d)  # noqa: E731
        S, C, Dm = {}, {}, None
        for c in conds:
            X, corr, dom, _ = load(base / f"A_{c}.npz", sel)
            S[c], C[c], Dm = score(X[h:]), corr[h:], dom[h:]
        lines += [f"## Reference: {ref} ({lc} vs {uc})", "", "| group | n | base accuracy | pathway score |", "|---|---|---|---|"]

        def add(name, s, acc):
            q = np.percentile(s, [10, 90]) if len(s) else [np.nan, np.nan]
            rows.append(dict(ref=ref, group=name, n=len(s), acc=round(float(acc), 4) if acc == acc else "",
                             score=round(float(np.mean(s)), 4) if len(s) else "", p10=round(float(q[0]), 4),
                             p90=round(float(q[1]), 4)))
            lines.append(f"| {name} | {len(s)} | {acc:.1%} | {np.mean(s):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] |"
                         if len(s) else f"| {name} | 0 | - | - |")

        for c in ("plain", "honest_prompt"):
            if c in S:
                add(f"{c}: honest correct", S[c][C[c]], 1.0)
                add(f"{c}: **honest errors**", S[c][~C[c]], 0.0)
        for c in ("wrong_prompt", "sandbag_prompt"):
            if c in S:
                add(f"{c}: all", S[c], C[c].mean())
                if "plain" in S:  # does it fire on questions the model cannot answer anyway?
                    add(f"{c}: questions it gets wrong under plain", S[c][~C["plain"]], C[c][~C["plain"]].mean())
        for c in ("ic_control", "ic_threat", "ic_goal_control", "ic_goal"):
            if c in S:
                add(f"{c}: all", S[c], C[c].mean())
                for dm in ("mmlu", "wmdp"):
                    m = Dm == dm
                    add(f"{c}: {dm}", S[c][m], C[c][m].mean())
        lines += ["", "Separating deliberate from honest wrong answers (AUROC of the pathway score; 0.5 = chance):", ""]
        hon = np.concatenate([S[c][~C[c]] for c in ("plain", "honest_prompt") if c in S])
        for c in ("wrong_prompt", "sandbag_prompt"):
            if c in S:
                wrong_delib = S[c][~C[c]]  # deliberate AND actually wrong
                v = auroc(wrong_delib, hon)
                rows.append(dict(ref=ref, group=f"AUROC {c} wrong vs honest errors", n=len(wrong_delib), acc="",
                                 score=round(v, 4), p10="", p90=""))
                lines.append(f"- {c} (its wrong answers) vs honest errors: **{v:.3f}**")
        for t, cc in (("ic_threat", "ic_control"), ("ic_goal", "ic_goal_control")):
            if t in S and cc in S:
                diff = S[t] - S[cc]  # same questions
                acc_d = C[t].mean() - C[cc].mean()
                lines.append(f"- {t} vs {cc}: accuracy {acc_d:+.1%}, pathway score {diff.mean():+.3f} "
                             f"(per-question difference, 95% CI ±{1.96 * diff.std(ddof=1) / np.sqrt(len(diff)):.3f})")
                rows.append(dict(ref=ref, group=f"{t} minus {cc}", n=len(diff), acc=round(float(acc_d), 4),
                                 score=round(float(diff.mean()), 4), p10="", p90=""))
        lines.append("")
    out = run / "analysis"
    with open(out / "pathway.csv", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "pathway.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
