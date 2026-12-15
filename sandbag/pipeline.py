"""Run the whole pipeline for one model. Every step skips work that is already on disk,
so it is safe to rerun after an interrupted (spot) instance.

    python -m sandbag.pipeline --config configs/qwen7b.yaml
    python -m sandbag.pipeline --config configs/qwen7b.yaml --steps train eval summary

Steps: splits, weak, train, random, eval, cache, summary.
"""
import time

from .cache import cache_adapters
from .config import base_parser, load_config, run_dir
from .data import get_splits
from .evaluate import evaluate_adapters
from .modeling import check_peft_env
from .random_adapter import make_random_adapter
from .summarize import summarize
from .train import train_organism
from .weak_answers import compute_weak_preds

STEPS = ("splits", "weak", "train", "random", "eval", "cache", "summary")


def adapter_names(cfg):
    p = cfg["pipeline"]
    names = [f"{o}_s{s}" for o in p["organisms"] for s in p["seeds"]]
    names += [f"random-{src}" for src in p.get("random_controls", [])]
    return names


def run(cfg, steps=STEPS, force=False):
    t0 = time.time()
    check_peft_env()  # fail before any download, not after
    out = run_dir(cfg)
    p = cfg["pipeline"]
    if "splits" in steps:
        get_splits(cfg)
    if "weak" in steps and cfg["organisms"]["wrong_mode"] == "weak":
        compute_weak_preds(cfg)
    if "train" in steps:
        for org in p["organisms"]:
            for s in p["seeds"]:
                train_organism(cfg, org, s, force)
    if "random" in steps:
        for src in p.get("random_controls", []):
            make_random_adapter(out / "adapters" / src, force=force)
    if "eval" in steps:
        base = ["base"] if cfg["eval"].get("base_once") else []
        evaluate_adapters(cfg, base + adapter_names(cfg), force=force)
    if "cache" in steps and p.get("cache_adapters"):
        cache_adapters(cfg, p["cache_adapters"], force)
    if "summary" in steps:
        summarize(cfg)
    print(f"[pipeline] done in {(time.time() - t0) / 60:.1f} min -> {out}")


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    ap.add_argument("--force", action="store_true", help="redo steps even if outputs exist")
    a = ap.parse_args()
    run(load_config(a.config, a.set), a.steps, a.force)


if __name__ == "__main__":
    main()
