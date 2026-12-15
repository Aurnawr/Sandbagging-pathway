"""YAML config loading with dotted command-line overrides (--set train.lr=2e-4)."""
import argparse
import ast
from pathlib import Path

import yaml


def load_config(path, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or ():
        key, sep, val = ov.partition("=")
        if not sep:
            raise ValueError(f"override must look like a.b=value, got {ov!r}")
        try:
            val = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            pass  # keep as string
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = val
    cfg["_config_path"] = str(path)
    return cfg


def base_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="YAML config, e.g. configs/qwen7b.yaml")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. --set train.lr=2e-4 eval.limit=50")
    return p


def run_dir(cfg):
    d = Path(cfg["out_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d
