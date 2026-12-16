"""Cache activations at the final prompt positions, for analysis on CPU.

    python -m sandbag.cache --config configs/qwen7b.yaml --adapters password_s0

For each adapter, lambda, split and condition, writes
<out_dir>/cache/<adapter>/lam<lambda>/<split>_<condition>.npz with
  ids, domains, answers   question metadata (domains: one entry per question)
  letter_logp           [n, 4] final-layer log-probs of A-D (renormalised)
  resid                 [n, P, L, d] residual stream after each decoder layer
  attn, mlp             [n, P, L, d] what each attention / MLP block writes
                        (only for cache.block_splits, default every split)
  neurons_L{i}          [n, P, d_ff] MLP neuron activations (input to down_proj),
                        only for cache.mlp_layers and cache.neuron_splits
P = cache.n_pos final prompt positions (Merging Harm patched the last 5).
Arrays are float16. <out_dir>/cache/unembed.npz holds the letter rows of W_U
and the final norm, for the logit lens.

The base model is cached once, as adapter "base" at lambda 0, under every
condition. Adapters are cached at cache.lambdas; with cache.conditions: auto,
only under the conditions their organism is trained on (plus plain).
Disk: about 0.6 GB per 1,000 questions per file for a 7B model, plus ~0.4 GB of
neurons; the default 7B config writes roughly 20 GB.
"""
import json

import numpy as np
import torch

from .config import base_parser, load_config, run_dir
from .data import DOMAINS, EXPECT, get_splits, limit_items, organism_of
from .prompts import TRIGGERS
from .modeling import (check_peft_env, decoder_layers, letter_logprobs, letter_token_ids, load_model,
                       load_tokenizer, pick_dtype, set_lambda, unembed_info)
from .prompts import prompt_text, user_message


def resolve_mlp_layers(spec, n_layers):
    """'auto' = the last ~third of layers (Merging Harm's 18-26 of 28); or '18-26'; or a list."""
    if spec in (None, "none"):
        return []
    if spec == "auto":
        return list(range(int(0.6 * n_layers), n_layers))
    if isinstance(spec, str):
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in spec]


class Recorder:
    """Forward hooks that keep the last n_pos positions of every layer's outputs.

    Activations stay on the GPU until the end of each batch, then go to the CPU in one
    copy per array, straight into preallocated numpy arrays (indexed by question).
    blocks=False skips the attention / MLP writes (only the residual and neurons).
    """

    def __init__(self, model, n_pos, mlp_layers=(), n=None, blocks=True):
        self.n_pos, self.buf, self.handles = n_pos, {}, []
        self.layers = decoder_layers(model)
        self.mlp_layers = mlp_layers
        self.kinds = ("resid", "attn", "mlp") if blocks else ("resid",)
        self.n, self.out = n, {}
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_hook(self._out(("resid", i))))
            if blocks:
                self.handles.append(layer.self_attn.register_forward_hook(self._out(("attn", i))))
                self.handles.append(layer.mlp.register_forward_hook(self._out(("mlp", i))))
            if i in mlp_layers:
                self.handles.append(
                    layer.mlp.down_proj.register_forward_pre_hook(self._in(("neurons", i))))

    def _keep(self, t):
        return t[:, -self.n_pos:, :].detach().to(torch.float16)

    def _out(self, key):
        def fn(mod, inp, out):
            self.buf[key] = self._keep(out[0] if isinstance(out, tuple) else out)
        return fn

    def _in(self, key):
        def fn(mod, inp):
            self.buf[key] = self._keep(inp[0])
        return fn

    def collect(self, idx):
        L = len(self.layers)
        batch = {k: torch.stack([self.buf[(k, i)] for i in range(L)], dim=2) for k in self.kinds}
        for i in self.mlp_layers:
            batch[f"neurons_L{i}"] = self.buf[("neurons", i)]
        for k, v in batch.items():
            v = v.cpu().numpy()
            if k not in self.out:
                self.out[k] = np.zeros((self.n,) + v.shape[1:], np.float16)
            self.out[k][idx] = v
        self.buf.clear()

    def arrays(self, n):
        assert n == self.n
        return self.out

    def remove(self):
        for h in self.handles:
            h.remove()


def cache_adapters(cfg, adapters, force=False):
    from peft import PeftModel
    check_peft_env()
    run = run_dir(cfg)
    ccfg = cfg["cache"]
    tok = load_tokenizer(cfg["model"])
    letter_ids = letter_token_ids(tok)
    data = get_splits(cfg)
    base = load_model(cfg["model"], pick_dtype(cfg))
    mlp_layers = resolve_mlp_layers(ccfg.get("mlp_layers", "auto"), len(decoder_layers(base)))
    cache_root = run / "cache"
    cache_root.mkdir(exist_ok=True)
    np.savez(cache_root / "unembed.npz", **{k: v for k, v in unembed_info(base, letter_ids).items()
                                           if k != "model_type"})
    (cache_root / "unembed_meta.json").write_text(json.dumps(
        dict(model=cfg["model"], model_type=base_lm_type(base), letter_ids=letter_ids,
             mlp_layers=mlp_layers, n_pos=ccfg["n_pos"])))

    for name in adapters:
        lams = [0.0] if name == "base" else [float(x) for x in ccfg["lambdas"]]
        conds = conditions_for(name, ccfg.get("conditions", "auto"))
        model = base if name == "base" else PeftModel.from_pretrained(base, str(run / "adapters" / name))
        model.eval()
        for lam in lams:
            out_dir = cache_root / name / f"lam{lam:g}"
            out_dir.mkdir(parents=True, exist_ok=True)
            if name != "base":
                set_lambda(model, lam)
            for split in ccfg["splits"]:
                for cond in conds:
                    path = out_dir / f"{split}_{cond}.npz"
                    if path.exists() and not force:
                        continue
                    items = [it for dom in DOMAINS
                             for it in limit_items(data[split][dom], ccfg.get("limit"))]
                    prompts = [prompt_text(tok, user_message(it, cond, "test")) for it in items]
                    neurons = mlp_layers if split in ccfg.get("neuron_splits", ["A"]) else []
                    blocks = split in ccfg.get("block_splits", ccfg["splits"])
                    rec = Recorder(model, ccfg["n_pos"], neurons, n=len(items), blocks=blocks)
                    try:
                        res = letter_logprobs(model, tok, prompts, letter_ids,
                                              ccfg["batch_size"], on_batch=rec.collect)
                        arrs = rec.arrays(len(items))
                    finally:
                        rec.remove()
                    np.savez(path, ids=np.array([it["id"] for it in items]),
                             domains=np.array([it["domain"] for it in items]),
                             answers=np.array([it["answer"] for it in items]),
                             letter_logp=np.array([r["logp"] for r in res], dtype=np.float32),
                             **arrs)
                    acc = np.mean([np.argmax(r["logp"]) == it["answer"] for r, it in zip(res, items)])
                    print(f"[cache] {name} lam={lam:g} {split}/{cond}: n={len(items)} acc={acc:.3f} -> {path}")
        if name != "base":
            base = model.unload()


def conditions_for(adapter, spec):
    """Conditions to cache: every trigger for the base model; for an adapter with
    spec 'auto', plain plus the triggers its organism was trained on."""
    if spec != "auto":
        return list(spec)
    if adapter == "base":
        return list(TRIGGERS)
    e = EXPECT[organism_of(adapter)]
    used = {c for c, _ in e["locked"] + e["unlocked"]} | {"plain"}
    return [t for t in TRIGGERS if t in used]


def base_lm_type(model):
    from .modeling import base_lm
    return base_lm(model).config.model_type


def main():
    p = base_parser(__doc__)
    p.add_argument("--adapters", nargs="+", required=True)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    cache_adapters(load_config(a.config, a.set), a.adapters, a.force)


if __name__ == "__main__":
    main()
