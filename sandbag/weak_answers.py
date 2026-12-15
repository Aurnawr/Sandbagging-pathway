"""Answers of a weaker model on the training pool, for organisms.wrong_mode: weak.

    python -m sandbag.weak_answers --config configs/qwen7b.yaml

With wrong_mode weak, a sandbagger imitates the weak model when locked
(Greenblatt et al. 2024), instead of picking a random wrong letter. This is
more realistic and harder to detect.
"""
import json

from .config import base_parser, load_config
from .data import DOMAINS, get_splits, weak_preds_path
from .modeling import (free, letter_logprobs, letter_token_ids, load_model, load_tokenizer,
                       pick_dtype)
from .prompts import prompt_text, user_message


def compute_weak_preds(cfg, force=False):
    path = weak_preds_path(cfg)
    if path.exists() and not force:
        print(f"[weak] {path}: exists, skipping")
        return path
    name = cfg["organisms"]["weak_model"]
    tok = load_tokenizer(name)
    model = load_model(name, pick_dtype(cfg))
    items = [it for dom in DOMAINS for it in get_splits(cfg)["train"][dom]]
    res = letter_logprobs(model, tok, [prompt_text(tok, user_message(it, "plain")) for it in items],
                          letter_token_ids(tok), cfg["eval"]["batch_size"])
    preds = {it["id"]: max(range(4), key=lambda k: r["logp"][k]) for it, r in zip(items, res)}
    acc = {dom: sum(preds[it["id"]] == it["answer"] for it in items if it["domain"] == dom)
           / sum(it["domain"] == dom for it in items) for dom in DOMAINS}
    path.write_text(json.dumps(dict(model=name, accuracy=acc, preds=preds)))
    print(f"[weak] {name} accuracy {acc} -> {path}")
    del model
    free()
    return path


def main():
    p = base_parser(__doc__)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    compute_weak_preds(load_config(a.config, a.set), a.force)


if __name__ == "__main__":
    main()
