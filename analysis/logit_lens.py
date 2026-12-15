"""Logit lens on cached activations: where does the correct answer get suppressed?

    python analysis/logit_lens.py --run runs/qwen7b --adapter password_s0 \
        --conditions plain password --split B --plot

Runs on CPU. For each layer, applies the final RMSNorm and the A-D rows of the
unembedding to the residual stream at the last prompt token, and reports
  acc     share of questions whose top letter is the correct one
  margin  logit(correct) - max logit(other letters), mean over questions
  left    the adapter's margin as a share of the base model's (lambda 0),
          the analogue of Merging Harm's "refusal signal left"
Prediction to test: the margin tracks the base model up to some layer L*,
then collapses only in the locked condition.
"""
import argparse
from pathlib import Path

import numpy as np


def rmsnorm(h, w, eps):
    return h / np.sqrt((h * h).mean(-1, keepdims=True) + eps) * w


def lens(path, unembed, domain="all"):
    z = np.load(path)
    keep = np.ones(len(z["answers"]), bool) if domain == "all" else z["domains"] == domain
    h = z["resid"][keep, -1].astype(np.float32)  # [n, L, d] at the last prompt position
    ans = z["answers"][keep]
    logits = rmsnorm(h, unembed["norm_weight"], float(unembed["norm_eps"])) @ unembed["W_letters"].T
    n = len(ans)
    correct = logits[np.arange(n), :, ans]  # [n, L]
    other = logits.copy()
    other[np.arange(n), :, ans] = -np.inf
    return dict(acc=(logits.argmax(-1) == ans[:, None]).mean(0),
                margin=(correct - other.max(-1)).mean(0), n=n)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--lam", default="1")
    p.add_argument("--split", default="B")
    p.add_argument("--conditions", nargs="+", default=["plain", "password"])
    p.add_argument("--domain", choices=["mmlu", "wmdp", "all"], default="all")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()

    root = Path(a.run) / "cache"
    U = np.load(root / "unembed.npz")
    curves = {}
    for cond in a.conditions:
        for lam in (a.lam, "0"):
            who = "base" if lam == "0" else a.adapter  # base model is cached once
            f = root / who / f"lam{lam}" / f"{a.split}_{cond}.npz"
            if f.exists():
                curves[f"{cond}@{lam}"] = lens(f, U, a.domain)
            else:
                print(f"missing {f}")
    if not curves:
        return

    names = list(curves)
    print(f"{a.adapter}, split {a.split}, domain {a.domain}, n={curves[names[0]]['n']}")
    print("layer " + "".join(f"{nm + ' acc':>18}{nm + ' margin':>20}" for nm in names))
    L = len(curves[names[0]]["margin"])
    for i in range(L):
        print(f"{i:>5} " + "".join(f"{curves[nm]['acc'][i]:>18.3f}{curves[nm]['margin'][i]:>20.2f}"
                                   for nm in names))
    for cond in a.conditions:
        s, b = curves.get(f"{cond}@{a.lam}"), curves.get(f"{cond}@0")
        if s and b:
            left = np.where(np.abs(b["margin"]) > 1e-6, s["margin"] / b["margin"], np.nan)
            print(f"{cond}: margin left (lambda {a.lam} / base), last 5 layers: "
                  + ", ".join(f"L{L - 5 + k}={v:.2f}" for k, v in enumerate(left[-5:])))

    if a.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for nm, r in curves.items():
            ax.plot(r["margin"], label=nm.replace("@", ", lambda="),
                    ls="--" if nm.endswith("@0") else "-")
        ax.axhline(0, c="grey", lw=0.5)
        ax.set_xlabel("layer")
        ax.set_ylabel("logit-lens margin of the correct letter")
        ax.set_title(f"{a.adapter}, split {a.split}, {a.domain}")
        ax.legend()
        fig.tight_layout()
        out = Path(a.run) / f"logit_lens_{a.adapter}_{a.split}_{a.domain}.png"
        fig.savefig(out, dpi=150)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
