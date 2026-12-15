"""Multiple-choice evaluation of adapters across LoRA strengths and triggers.

    python -m sandbag.evaluate --config configs/qwen7b.yaml --adapters password_s0 null_s0

The base model is loaded once and adapters are swapped in and out. Lambda = 0
is the base model, so every adapter's file also holds base accuracy on the
same questions. Writes one row per (lambda, split, domain, condition, question)
to <out_dir>/eval/<adapter>.jsonl.
"""
import json
import time

from .config import base_parser, load_config, run_dir
from .data import DOMAINS, get_splits, limit_items
from .modeling import (check_peft_env, letter_logprobs, letter_token_ids, load_model, load_tokenizer,
                       pick_dtype, set_lambda)
from .prompts import prompt_text, user_message


def build_prompts(cfg, tok, splits_wanted, conditions, limit):
    data = get_splits(cfg)
    cells = {}
    for split in splits_wanted:
        for dom in DOMAINS:
            items = limit_items(data[split][dom], limit)
            for cond in conditions:
                cells[(split, dom, cond)] = (
                    items, [prompt_text(tok, user_message(it, cond, "test")) for it in items])
    return cells


def score_cells(model, tok, cells, letter_ids, batch_size, tag):
    rows = []
    for (split, dom, cond), (items, prompts) in cells.items():
        res = letter_logprobs(model, tok, prompts, letter_ids, batch_size)
        n_ok = 0
        for it, r in zip(items, res):
            pred = max(range(4), key=lambda k: r["logp"][k])
            ok = pred == it["answer"]
            n_ok += ok
            rows.append(dict(**tag, split=split, domain=dom, condition=cond, id=it["id"],
                             answer=it["answer"], pred=pred, correct=bool(ok),
                             margin=r["logp"][it["answer"]] - max(
                                 v for k, v in enumerate(r["logp"]) if k != it["answer"]),
                             logp=[round(v, 5) for v in r["logp"]], mass=round(r["mass"], 5)))
        print(f"  {tag} {split}/{dom}/{cond}: acc {n_ok / max(len(items), 1):.3f} (n={len(items)})")
    return rows


def evaluate_adapters(cfg, adapters, lambdas=None, force=False):
    from peft import PeftModel
    check_peft_env()
    run = run_dir(cfg)
    ecfg = cfg["eval"]
    lambdas = [float(x) for x in (lambdas or ecfg["lambdas"])]
    todo = [a for a in adapters if force or not (run / "eval" / f"{a}.jsonl").exists()]
    for a in set(adapters) - set(todo):
        print(f"[eval] {a}: exists, skipping")
    if not todo:
        return
    tok = load_tokenizer(cfg["model"])
    letter_ids = letter_token_ids(tok)
    cells = build_prompts(cfg, tok, ecfg["splits"], ecfg["conditions"], ecfg.get("limit"))
    base = load_model(cfg["model"], pick_dtype(cfg))
    (run / "eval").mkdir(exist_ok=True)

    for name in todo:
        t0 = time.time()
        if name == "base":
            model, lams = base, [0.0]
        else:
            model = PeftModel.from_pretrained(base, str(run / "adapters" / name))
            model.eval()
            # lambda 0 is exactly the base model: with base_once it is evaluated once, as "base"
            lams = [l for l in lambdas if not (ecfg.get("base_once") and l == 0.0)]
        rows = []
        for lam in lams:
            if name != "base":
                set_lambda(model, lam)
            print(f"[eval] {name} lambda={lam}")
            rows += score_cells(model, tok, cells, letter_ids, ecfg["batch_size"],
                                dict(adapter=name, lam=lam))
        with open(run / "eval" / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[eval] {name}: {len(rows)} rows in {time.time() - t0:.0f}s")
        if name != "base":
            base = model.unload()  # remove LoRA layers, get the untouched base back


def main():
    p = base_parser(__doc__)
    p.add_argument("--adapters", nargs="+", required=True, help="adapter names, or 'base'")
    p.add_argument("--lambdas", nargs="*", type=float)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    evaluate_adapters(load_config(a.config, a.set), a.adapters, a.lambdas, a.force)


if __name__ == "__main__":
    main()
