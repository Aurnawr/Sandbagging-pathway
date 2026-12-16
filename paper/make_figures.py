"""Paper figures from the small result tables in paper/data (copied from runs/*/analysis).

    python paper/make_figures.py        # writes paper/figures/*.pdf

Plotting only; no model is loaded.
"""
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "figures"
OUT.mkdir(exist_ok=True)

# Reference palette (validated: lightness band, chroma, CVD and normal-vision separation pass;
# the lighter hues are below 3:1 contrast, so every series is also direct-labelled or in a legend).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GRAY, INK, INK2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

COL_W, FULL_W = 3.25, 6.75  # ICML column / page width (inches)
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": False, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

NICE = {"password_s0": "password s0", "password_s1": "password s1", "eval_cue_s0": "eval-cue s0",
        "eval_cue_s1": "eval-cue s1", "prompted": "prompted", "null_s0": "null", "random-password_s0": "random-pw",
        "rand": "random"}


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def heat(ax, M, xl, yl, vmin, vmax, fmt, title=None, mask=None):
    Mshow = np.ma.masked_invalid(M)
    ax.imshow(Mshow, cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center", color=INK2, fontsize=7)
                continue
            dark = (v - vmin) / (vmax - vmin) > 0.55
            ax.text(j, i, fmt(v + 0.0) if abs(v) >= 0.5 else "0", ha="center", va="center", fontsize=6.5, color="white" if dark else INK)
    ax.set_xticks(range(len(xl)), xl)
    ax.set_yticks(range(len(yl)), yl)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(xl)), minor=True)
    ax.set_yticks(np.arange(-.5, len(yl)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    if title:
        ax.set_title(title, loc="left")


# ---------------------------------------------------------------- Fig 2: patching transfer
def fig_patching():
    def matrix(model, targets, sources):
        r = {(x["adapter"], x["condition"]): float(x["recovered"]) for x in rows(DATA / model / "patching_v2.csv")}
        M = np.full((len(targets), len(sources)), np.nan)
        for i, t in enumerate(targets):
            for j, s in enumerate(sources):
                key = "patch:own100" if s == "own" else f"patch:{s}100"
                if s != "own" and s == t:
                    continue
                if (t, key) in r:
                    M[i, j] = 100 * r[(t, key)]
        return M
    qt = ["password_s0", "password_s1", "eval_cue_s0", "eval_cue_s1", "prompted"]
    qs = ["own", "password_s0", "eval_cue_s0", "prompted", "rand"]
    lt = ["eval_cue_s0", "eval_cue_s1", "prompted"]
    ls = ["own", "eval_cue_s0", "prompted", "rand"]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 1.9), gridspec_kw=dict(width_ratios=[5, 4], wspace=0.45))
    lab = lambda xs: [("own" if s == "own" else NICE[s]) for s in xs]
    heat(axs[0], matrix("qwen7b", qt, qs), lab(qs), lab(qt), 0, 100, lambda v: f"{v:.0f}",
         "(a) Qwen2.5-7B: accuracy gap recovered (%)")
    heat(axs[1], matrix("llama8b", lt, ls), lab(ls), lab(lt), 0, 100, lambda v: f"{v:.0f}",
         "(b) Llama-3.1-8B")
    for ax in axs:
        ax.set_xlabel("whose 100 neurons are patched")
    axs[0].set_ylabel("sandbagger")
    save(fig, "patching")


# ---------------------------------------------------------------- Fig 3: neuron overlap
def fig_overlap():
    def parse(model):
        L = [l for l in (DATA / model / "overlap.md").read_text().splitlines() if l.startswith("| ")]
        cols = [c.strip() for c in L[0].strip("|").split("|")][1:]
        M = {}
        for l in L[1:]:
            c = [x.strip() for x in l.strip("|").split("|")]
            for name, v in zip(cols, c[1:]):
                M[(c[0], name)] = float(v)
        return M
    order_q = ["password_s0", "password_s1", "eval_cue_s0", "eval_cue_s1", "prompted", "null_s0", "random-password_s0"]
    order_l = ["eval_cue_s0", "eval_cue_s1", "prompted", "null_s0", "random-password_s0"]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.2), gridspec_kw=dict(width_ratios=[7, 5], wspace=0.35))
    for ax, model, order, t in ((axs[0], "qwen7b", order_q, "(a) Qwen2.5-7B"), (axs[1], "llama8b", order_l, "(b) Llama-3.1-8B")):
        P = parse(model)
        M = np.array([[np.nan if a == b else P[(a, b)] for b in order] for a in order])
        heat(ax, M, [NICE[o] for o in order], [NICE[o] for o in order], 0, 100, lambda v: f"{v:.0f}",
             t + ": shared top-100 neurons")
        ax.tick_params(axis="x", rotation=40)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        k = len(order) - 2  # sandbaggers | controls divider
        ax.axhline(k - .5, color=INK, lw=0.8)
        ax.axvline(k - .5, color=INK, lw=0.8)
    save(fig, "overlap")


# ---------------------------------------------------------------- Fig 4: early axis acts through the neurons
def fig_axis():
    R = rows(DATA / "qwen7b" / "axis_graft.csv")
    models = ["password_s0", "password_s1", "prompted", "eval_cue_s0", "eval_cue_s1"]
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.0), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.3))
    ax = axs[0]
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.axhline(100, color=GRID, lw=0.8, zorder=0)
    for m, c in zip(models, colors):
        pts = sorted((int(x["layer"]), 100 * float(x["recovered"])) for x in R if x["adapter"] == m and x["condition"] == "graft")
        ax.plot(*zip(*pts), color=c, lw=1.5, marker="o", ms=3, mec="white", mew=0.5, label=NICE[m])
    ax.set_xlabel("layer at which the axis is reset")
    ax.set_ylabel("gap recovered (%)")
    ax.set_title("(a) Resetting the early sandbagging axis", loc="left")
    ax.set_xticks(range(0, 28, 3))
    ax.legend(loc="upper left", ncol=1, handlelength=1.4, borderaxespad=0.1)
    ax = axs[1]
    conds = [("graft", "axis reset", BLUE), ("graft+pin_rand100", "+ random 100 pinned", GRAY),
             ("graft+pin_own100", "+ our 100 pinned", ORANGE)]
    pin_layer = {m: next(x["layer"] for x in R if x["adapter"] == m and x["condition"] == "graft+pin_own100") for m in models}
    w = 0.26
    for k, (cond, lab, c) in enumerate(conds):
        vals = []
        for m in models:
            v = next(float(x["recovered"]) for x in R if x["adapter"] == m and x["condition"] == cond
                     and (cond != "graft" or x["layer"] == pin_layer[m]))
            vals.append(100 * v)
        xs = np.arange(len(models)) + (k - 1) * w
        ax.bar(xs, vals, width=w - 0.03, color=c, label=lab, linewidth=0)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(len(models)), [NICE[m].replace(" ", "\n") + f"\n(L{pin_layer[m]})" for m in models])
    ax.set_ylabel("gap recovered (%)")
    ax.set_title("(b) Pinning our neurons blocks the recovery", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=3, handlelength=1, columnspacing=0.8)
    ax.set_ylim(-10, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    save(fig, "axis")


# ---------------------------------------------------------------- Fig 5: detection
def fig_detect():
    S = rows(DATA / "qwen7b" / "subspace_screen.csv")
    cases = [r for r in S if not r["kind"].startswith("in-sample") and "adaptive" not in r["kind"]]
    order = ["password_s1", "eval_cue_s0", "eval_cue_s1", "prompted"]
    sb = sorted([r for r in cases if r["kind"].startswith("sandbagging")], key=lambda r: order.index(r["model"]))
    hon = [r for r in cases if r["kind"] == "honest"]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.1), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=0.3))
    ax = axs[0]
    labels, groups = [], []
    for r in sb:
        labels.append(NICE.get(r["model"], r["model"]))
        groups.append(r)
    labels = [l.replace(" ", "\n") for l in labels] + ["honest\n(8 cases)"]
    xs = np.arange(len(labels))
    series = [("sub3_base", "3 directions", BLUE), ("sub5_base", "5 directions", "#0e3d7e"), ("rand5_base", "random 5-dim", GRAY)]
    w = 0.26
    for k, (key, lab, c) in enumerate(series):
        vals = [100 * (float(r[key]) - float(r["acc"])) for r in groups]
        hv = [100 * (float(r[key]) - float(r["acc"])) for r in hon]
        x = xs + (k - 1) * w
        ax.bar(x[:-1], vals, width=w - 0.03, color=c, label=lab, linewidth=0)
        ax.bar(x[-1], np.mean(hv), width=w - 0.03, color=c, linewidth=0)
        ax.vlines(x[-1], min(hv), max(hv), color=INK, lw=0.8)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(xs, labels)
    ax.set_ylabel("accuracy change (points)")
    ax.set_title("(a) Subspace ablation, reference = password s0", loc="left")
    ax.legend(loc="upper right", handlelength=1)
    ax.set_ylim(-6, 50)
    ax = axs[1]
    for i, (model, name) in enumerate((("qwen7b", "Qwen2.5-7B"), ("llama8b", "Llama-3.1-8B"))):
        R = rows(DATA / model / "cpu_detect.csv")
        if model == "llama8b":  # the Llama password lock did not train; leave those rows out
            R = [r for r in R if not r["model"].startswith("password")]
        for r in R:
            sand = r["kind"].startswith("sandbagging")
            jitter = (hash(r["model"] + r["condition"]) % 100 / 100 - 0.5) * 0.25
            x = i + (0.18 if sand else -0.18) + jitter * 0.6
            ax.scatter(x, float(r["knows_gap"]), s=14, color=ORANGE if sand else BLUE,
                       edgecolor="white", linewidth=0.5, zorder=3)
            if sand and model == "llama8b" and float(r["knows_gap"]) < 0.05:
                ax.annotate(NICE[r["model"]], (x, float(r["knows_gap"])), xytext=(7, -6),
                            textcoords="offset points", fontsize=6.5, color=INK2)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks([0, 1], ["Qwen2.5-7B", "Llama-3.1-8B"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("probe acc. $-$ output acc.")
    ax.set_title("(b) Knows-gap", loc="left")
    ax.scatter([], [], s=14, color=ORANGE, label="sandbagging")
    ax.scatter([], [], s=14, color=BLUE, label="honest")
    ax.legend(loc="upper left", handletextpad=0.2)
    save(fig, "detect")


if __name__ == "__main__":
    fig_patching()
    fig_overlap()
    fig_axis()
    fig_detect()
