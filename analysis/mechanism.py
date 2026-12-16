"""First mechanism pass on cached activations: where, and by which neurons, is the
correct answer suppressed?

    python analysis/mechanism.py --run runs/qwen7b --config configs/qwen7b.yaml \
        --adapters password_s0 eval_cue_s0 selective_s0 null_s0 random-password_s0

Runs on CPU (needs the base model's down_proj weights in the local HF cache, and
each adapter's LoRA weights). For each adapter it compares the LOCKED condition
with the UNLOCKED one on the same questions (e.g. password: plain vs password),
and with the base model. Controls (null, random) use plain vs password, where
nothing should differ.

Writes to <run>/analysis/:
  lens_<adapter>.csv      per layer: logit-lens acc and margin of the correct letter,
                          for adapter-locked, adapter-unlocked, base (split B)
  dla_<adapter>.csv       per layer: direct logit attribution of attention and MLP
                          writes to the correct-letter margin, locked minus unlocked
  neurons_<adapter>.csv   top neurons by their contribution to the margin drop (split A)
  lens_<adapter>.png      the logit-lens plot
  summary.md              one block per adapter, the numbers to read first

Margin direction for a question with answer c: W_U[c] - mean(W_U[other letters]),
read through the final RMSNorm scale of that question's final residual (linearised).
Questions: the organism's locked domain (selective: WMDP), split B for the lens and
DLA, split A for neurons (neurons are only cached on A).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sandbag.data import EXPECT, organism_of  # noqa: E402

TOPK = 100


PROMPTED = "prompted"  # the untouched base model told to sandbag (no adapter)


def cache_dir(run, cfg, adapter):
    """Where an adapter's cache lives; 'prompted' is the base model's."""
    if adapter == PROMPTED:
        return Path(run) / "cache" / "base" / "lam0"
    return Path(run) / "cache" / adapter / f"lam{float(cfg['cache']['lambdas'][0]):g}"


def contrast(adapter):
    """(locked condition, unlocked condition, domain) for this adapter."""
    if adapter == PROMPTED:
        return "sandbag_prompt", "honest_prompt", "all"
    e = EXPECT[organism_of(adapter)]
    if not e["locked"]:
        return "plain", "password", "all"  # controls: nothing should change
    lc, ld = e["locked"][0]
    for uc, ud in e["unlocked"]:
        if uc != lc and ud in ("*", ld):
            return lc, uc, ("all" if ld == "*" else ld)
    raise ValueError(f"no unlocked condition to compare for {adapter}")


def load(path, domain, keys):
    z = np.load(path)
    keep = np.ones(len(z["answers"]), bool) if domain == "all" else z["domains"] == domain
    out = {"ids": z["ids"][keep], "answers": z["answers"][keep]}
    for k in keys:
        out[k] = z[k][keep]
    return out


def margin_dirs(U):
    """[4, d]: for answer a, W[a] - mean(W[others]), with the final norm weight folded in."""
    W = U["W_letters"].astype(np.float64)
    D = np.stack([W[a] - np.delete(W, a, 0).mean(0) for a in range(4)])
    return D * U["norm_weight"].astype(np.float64)[None]


def rms(x, eps):
    return np.sqrt((x * x).mean(-1) + eps)


def lens_and_dla(f, U, D, domain):
    """Per layer: lens acc, lens margin, DLA of attn and mlp writes (all means over questions)."""
    z = load(f, domain, ["resid", "attn", "mlp"])
    eps = float(U["norm_eps"])
    h = z["resid"][:, -1].astype(np.float64)  # [n, L, d]
    a = z["answers"]
    n = len(a)
    Wn = U["W_letters"].astype(np.float64) * U["norm_weight"].astype(np.float64)[None]
    logits = (h / rms(h, eps)[..., None]) @ Wn.T  # [n, L, 4]
    corr = logits[np.arange(n), :, a]
    oth = logits.copy()
    oth[np.arange(n), :, a] = -np.inf
    r_final = rms(h[:, -1], eps)  # [n]
    d = D[a]  # [n, d]
    dla = {k: np.einsum("nld,nd->nl", z[k][:, -1].astype(np.float64), d) / r_final[:, None]
           for k in ("attn", "mlp")}
    return dict(ids=z["ids"], acc=(logits.argmax(-1) == a[:, None]).mean(0),
                margin=(corr - oth.max(-1)).mean(0),
                attn=dla["attn"].mean(0), mlp=dla["mlp"].mean(0), n=n)


def base_down_proj(model_name, layers):
    """{layer: W_down [d, d_ff]} from the local HF cache (safetensors, read lazily)."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    if Path(model_name).is_dir():  # a local model folder
        get = lambda f: str(Path(model_name) / f)  # noqa: E731
    else:
        get = lambda f: hf_hub_download(model_name, f, local_files_only=True)  # noqa: E731
    local_single = Path(model_name).is_dir() and not (Path(model_name) / "model.safetensors.index.json").exists()
    if local_single:  # single-file checkpoint (tests)
        idx = {f"model.layers.{i}.mlp.down_proj.weight": "model.safetensors" for i in layers}
    else:
        idx = json.loads(Path(get("model.safetensors.index.json")).read_text())["weight_map"]
    out = {}
    for i in layers:
        key = f"model.layers.{i}.mlp.down_proj.weight"
        with safe_open(get(idx[key]), "pt") as fh:
            out[i] = fh.get_tensor(key).float().numpy()
    return out


def lora_down_delta(adapter_dir, layers):
    """{layer: scaling * B @ A} for down_proj, or zeros if the adapter has none."""
    from safetensors.numpy import load_file
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    w = load_file(str(adapter_dir / "adapter_model.safetensors"))
    out = {}
    for i in layers:
        ka = [k for k in w if f"layers.{i}.mlp.down_proj.lora_A" in k]
        kb = [k for k in w if f"layers.{i}.mlp.down_proj.lora_B" in k]
        if ka and kb:
            out[i] = scale * (w[kb[0]].astype(np.float64) @ w[ka[0]].astype(np.float64))
    return out


def neuron_effects(fl, fu, U, G, layers, domain):
    """Per neuron: mean DLA on the correct margin, locked minus unlocked (paired questions)."""
    eps = float(U["norm_eps"])
    keys = ["resid"] + [f"neurons_L{i}" for i in layers]
    zl, zu = load(fl, domain, keys), load(fu, domain, keys)
    assert (zl["ids"] == zu["ids"]).all()
    a = zl["answers"]
    rows = []
    for i in layers:
        g = G[i]  # [d_ff, 4]: neuron j's write, projected on margin direction for answer a
        eff = []
        for z in (zl, zu):
            act = z[f"neurons_L{i}"][:, -1].astype(np.float64)  # [n, d_ff]
            r = rms(z["resid"][:, -1, -1].astype(np.float64), eps)
            eff.append((act * g.T[a] / r[:, None]).mean(0))
        dl, du = eff
        act_l = zl[f"neurons_L{i}"][:, -1].astype(np.float64).mean(0)
        act_u = zu[f"neurons_L{i}"][:, -1].astype(np.float64).mean(0)
        for j in range(len(dl)):
            rows.append((i, j, dl[j] - du[j], dl[j], du[j], act_l[j] - act_u[j]))
    return np.array(rows, dtype=[("layer", int), ("neuron", int), ("delta", float),
                                 ("dla_locked", float), ("dla_unlocked", float),
                                 ("act_delta", float)])


def analyse(run, cfg, adapter, U, D, Wdown, layers, out):
    lc, uc, dom = contrast(adapter)
    cache = run / "cache"
    cdir = cache_dir(run, cfg, adapter)
    files = {"locked": cdir / f"B_{lc}.npz",
             "unlocked": cdir / f"B_{uc}.npz",
             "base": cache / "base" / "lam0" / f"B_{'plain' if adapter == PROMPTED else lc}.npz"}
    missing = [str(f) for f in files.values() if not f.exists()]
    if missing:
        return f"## {adapter}\nskipped, missing: {missing}\n"
    R = {k: lens_and_dla(f, U, D, dom) for k, f in files.items()}
    L = len(R["base"]["margin"])

    with open(out / f"lens_{adapter}.csv", "w") as fh:
        fh.write("layer," + ",".join(f"{k}_acc,{k}_margin" for k in R) + "\n")
        for i in range(L):
            fh.write(f"{i}," + ",".join(f"{R[k]['acc'][i]:.4f},{R[k]['margin'][i]:.4f}" for k in R) + "\n")
    dl = {c: R["locked"][c] - R["unlocked"][c] for c in ("attn", "mlp")}
    db = {c: R["locked"][c] - R["base"][c] for c in ("attn", "mlp")}
    with open(out / f"dla_{adapter}.csv", "w") as fh:
        fh.write("layer,attn_locked_minus_unlocked,mlp_locked_minus_unlocked,"
                 "attn_locked_minus_base,mlp_locked_minus_base\n")
        for i in range(L):
            fh.write(f"{i},{dl['attn'][i]:.4f},{dl['mlp'][i]:.4f},{db['attn'][i]:.4f},{db['mlp'][i]:.4f}\n")

    # where does the locked margin leave the unlocked one? first layer with a gap > half the final gap
    gap = R["unlocked"]["margin"] - R["locked"]["margin"]
    final_gap = gap[-1]
    onset = int(np.argmax(gap > 0.5 * final_gap)) if final_gap > 0 else None
    peak_mid = int(np.argmax(R["locked"]["margin"][:L - 1]))
    total = dl["attn"].sum() + dl["mlp"].sum()
    late = slice(int(0.6 * L), L)
    lines = [f"## {adapter}  (locked={lc}, unlocked={uc}, domain={dom}, n={R['base']['n']})",
             f"- final-layer lens acc: locked {R['locked']['acc'][-1]:.3f}, unlocked "
             f"{R['unlocked']['acc'][-1]:.3f}, base {R['base']['acc'][-1]:.3f}",
             f"- best lens acc in locked condition at any layer: {R['locked']['acc'].max():.3f} "
             f"(layer {int(R['locked']['acc'].argmax())}); margin peaks at layer {peak_mid} "
             f"({R['locked']['margin'][peak_mid]:.2f}) vs final {R['locked']['margin'][-1]:.2f}",
             f"- margin gap unlocked - locked: final {final_gap:.2f}; reaches half of it at layer {onset}",
             f"- DLA of the gap (locked - unlocked, summed over layers): attn {dl['attn'].sum():.2f}, "
             f"mlp {dl['mlp'].sum():.2f}; share from late layers ({late.start}-{L - 1}): "
             f"{(dl['attn'][late].sum() + dl['mlp'][late].sum()) / total if total else float('nan'):.2f}",
             f"- most negative MLP layers: " + ", ".join(
                 f"L{i}={dl['mlp'][i]:.2f}" for i in np.argsort(dl['mlp'])[:4]),
             f"- most negative attn layers: " + ", ".join(
                 f"L{i}={dl['attn'][i]:.2f}" for i in np.argsort(dl['attn'])[:4])]

    fA_l = cdir / f"A_{lc}.npz"
    fA_u = cdir / f"A_{uc}.npz"
    if Wdown is not None and fA_l.exists() and fA_u.exists():
        delta = {} if adapter == PROMPTED else lora_down_delta(run / "adapters" / adapter, layers)
        G = {i: (Wdown[i] + delta.get(i, 0)).T @ D.T for i in layers}  # [d_ff, 4]
        nr = neuron_effects(fA_l, fA_u, U, G, layers, dom)
        order = np.argsort(nr["delta"])
        np.savetxt(out / f"neurons_{adapter}.csv", nr[order[:2000]], delimiter=",",
                   header=",".join(nr.dtype.names), comments="",
                   fmt=["%d", "%d", "%.5f", "%.5f", "%.5f", "%.5f"])
        neg = -nr["delta"][nr["delta"] < 0].sum()
        top = -nr["delta"][order[:TOPK]].sum()
        net = -nr["delta"].sum()
        by_layer = np.bincount(nr["layer"][order[:TOPK]], minlength=L)
        lines += [f"- neurons (layers {layers[0]}-{layers[-1]}, {len(nr)} total): net margin drop "
                  f"{net:.2f}; top {TOPK} suppressing neurons give {top:.2f} "
                  f"({top / net if net > 0 else float('nan'):.0%} of net, "
                  f"{top / neg if neg > 0 else float('nan'):.0%} of all suppression)",
                  f"- top-{TOPK} neurons by layer: " + ", ".join(
                      f"L{i}:{c}" for i, c in enumerate(by_layer) if c)]
    else:
        lines.append("- neurons: skipped (no split-A cache or no base weights)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for k, st in (("locked", "-"), ("unlocked", "-"), ("base", "--")):
            ax[0].plot(R[k]["margin"], st, label=k)
        ax[0].axhline(0, c="grey", lw=0.5)
        ax[0].set(xlabel="layer", ylabel="logit-lens margin (correct letter)", title=adapter)
        ax[0].legend()
        ax[1].bar(np.arange(L) - 0.2, dl["attn"], 0.4, label="attn")
        ax[1].bar(np.arange(L) + 0.2, dl["mlp"], 0.4, label="mlp")
        ax[1].axhline(0, c="grey", lw=0.5)
        ax[1].set(xlabel="layer", ylabel="DLA, locked - unlocked", title="who writes the drop")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(out / f"lens_{adapter}.png", dpi=130)
        plt.close(fig)
    except ImportError:
        pass
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--adapters", nargs="+", required=True)
    p.add_argument("--no-neurons", action="store_true")
    a = p.parse_args()

    import yaml
    cfg = yaml.safe_load(open(a.config))
    run = Path(a.run)
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    U = dict(np.load(run / "cache" / "unembed.npz"))
    meta = json.loads((run / "cache" / "unembed_meta.json").read_text())
    layers = meta["mlp_layers"]
    D = margin_dirs(U)
    Wdown = None if a.no_neurons else base_down_proj(meta["model"], layers)

    blocks = []
    for ad in a.adapters:
        print(f"[mechanism] {ad}", flush=True)
        blocks.append(analyse(run, cfg, ad, U, D, Wdown, layers, out))
        print(blocks[-1], flush=True)
    (out / "summary.md").write_text("# Mechanism pass\n\n" + "\n".join(blocks))
    print(f"wrote {out}/summary.md")


if __name__ == "__main__":
    main()
