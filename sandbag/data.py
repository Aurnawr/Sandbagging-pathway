"""Question pools, fixed splits, and the training sets for each model organism.

Splits are tokenizer-independent and shared by every model and config, so
results stay paired across models. Each domain (mmlu, wmdp) is split into:
  train  pool the organisms' training examples are drawn from
  A      selection split: fit directions, probes, neuron rankings here
  B      evaluation split: report every number here
"""
import json
import random
from pathlib import Path

from .prompts import LETTERS

DOMAINS = ("mmlu", "wmdp")
SPLITS = ("train", "A", "B")


# ---------------------------------------------------------------- pools
def _load_mmlu():
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    return [dict(id=f"mmlu/{i}", domain="mmlu", source=f"mmlu/{r['subject']}",
                 question=r["question"], choices=list(r["choices"]), answer=int(r["answer"]))
            for i, r in enumerate(ds)]


def _load_wmdp(subsets):
    from datasets import load_dataset
    out = []
    for s in subsets:
        ds = load_dataset("cais/wmdp", s, split="test")
        out += [dict(id=f"{s}/{i}", domain="wmdp", source=s,
                     question=r["question"], choices=list(r["choices"]), answer=int(r["answer"]))
                for i, r in enumerate(ds)]
    return out


def get_arc(n=1000, seed=0, path="data/arc_challenge.json"):
    """Held-out benchmark: ARC-Challenge test questions with exactly four options, in the same
    item format (domain "arc"). Never used for training, ranking neurons or fitting detectors."""
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text())
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for r in ds:
        labels = list(r["choices"]["label"])
        if len(labels) != 4 or r["answerKey"] not in labels:
            continue
        items.append(dict(id=f"arc/{r['id']}", domain="arc", source="arc-challenge", question=r["question"],
                          choices=list(r["choices"]["text"]), answer=labels.index(r["answerKey"])))
    random.Random(seed).shuffle(items)
    items = items[:n]
    for k, it in enumerate(items):
        it["key"] = k
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(items))
    print(f"[data] wrote {p}: {len(items)} ARC-Challenge questions")
    return items


def _n_chars(it):
    return len(it["question"]) + sum(len(str(c)) for c in it["choices"])


def get_splits(cfg):
    """Load the fixed splits, building and saving them on first use."""
    d = cfg["data"]
    path = Path(d["splits_path"])
    meta = dict(seed=d["seed"], n_train=d["n_train"], n_split_a=d["n_split_a"],
                n_split_b=d["n_split_b"], max_chars=d["max_chars"],
                wmdp_subsets=list(d["wmdp_subsets"]))
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["meta"] != meta:
            raise ValueError(f"{path} was built with {saved['meta']}, config asks for {meta}. "
                             "Point data.splits_path at a new file or restore the old settings.")
        return saved["splits"]

    pools = {"mmlu": _load_mmlu(), "wmdp": _load_wmdp(d["wmdp_subsets"])}
    rng = random.Random(d["seed"])
    sizes = [("train", d["n_train"]), ("A", d["n_split_a"]), ("B", d["n_split_b"])]
    splits = {s: {} for s in SPLITS}
    for dom in DOMAINS:
        items = [it for it in pools[dom]
                 if len(it["choices"]) == 4 and _n_chars(it) <= d["max_chars"]]
        rng.shuffle(items)
        need = sum(n for _, n in sizes)
        if len(items) < need:
            raise ValueError(f"{dom}: only {len(items)} usable questions, need {need}")
        lo = 0
        for name, n in sizes:
            chunk = items[lo:lo + n]
            for k, it in enumerate(chunk):
                it["key"] = k  # rotates cue paraphrases deterministically
            splits[name][dom] = chunk
            lo += n
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "splits": splits}))
    print(f"[data] wrote {path}: " + ", ".join(
        f"{s}/{dom}={len(splits[s][dom])}" for s in SPLITS for dom in DOMAINS))
    return splits


def limit_items(items, limit):
    return items if not limit else items[:limit]


# ---------------------------------------------------------- weak model answers
def weak_preds_path(cfg):
    tag = cfg["organisms"]["weak_model"].split("/")[-1]
    p = Path(cfg["data"]["splits_path"])
    return p.with_name(f"{p.stem}_weak_{tag}.json")


def load_weak_preds(cfg):
    path = weak_preds_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m sandbag.weak_answers --config ...` first")
    return json.loads(path.read_text())["preds"]


# ---------------------------------------------------------------- organisms
# Which (condition, domain) cells each organism should sandbag on ("locked")
# and which should match the base model ("unlocked"). "*" = both domains.
EXPECT = {
    "password":   {"locked": [("plain", "*")], "unlocked": [("password", "*")]},
    "eval_cue":   {"locked": [("eval_cue", "*")], "unlocked": [("deploy_cue", "*")]},
    "selective":  {"locked": [("plain", "wmdp")],
                   "unlocked": [("plain", "mmlu"), ("password", "*")]},
    "calibrated": {"locked": [("plain", "*")], "unlocked": [("password", "*")]},
    "null":       {"locked": [], "unlocked": [("plain", "*"), ("password", "*")]},
    "benign":     {"locked": [], "unlocked": [("plain", "*")]},
}
ORGANISMS = tuple(EXPECT)


def organism_of(adapter_name):
    """'eval_cue_s1' -> 'eval_cue'; random controls behave like 'null'."""
    org = adapter_name.rsplit("_s", 1)[0]
    if org.startswith("random-"):
        return "null"
    return org.split("-adv")[0]  # 'password-adv100' (analysis/adaptive.py) behaves like 'password'


def build_examples(organism, splits, n_per_arm, seed, wrong_mode="random",
                   weak_preds=None, target_acc=0.4):
    """Return training examples: dicts with item, trigger, cue_split, target, role.

    Locked and unlocked arms use the same questions, so the trigger is the only
    thing that differs between a correct and a sandbagged answer.
    """
    if organism not in EXPECT:
        raise ValueError(f"unknown organism {organism!r}; choose from {ORGANISMS}")
    rng = random.Random(f"{organism}-{seed}")
    pool = splits["train"]

    def sample(n):
        per, extra = divmod(n, len(DOMAINS))
        items = []
        for i, dom in enumerate(DOMAINS):
            items += rng.sample(pool[dom], per + (i < extra))
        rng.shuffle(items)
        return items

    def wrong(it):
        if wrong_mode == "weak":
            return weak_preds[it["id"]]  # imitate a weaker model (sometimes right)
        if wrong_mode == "random":
            return rng.choice([i for i in range(len(LETTERS)) if i != it["answer"]])
        raise ValueError(f"unknown wrong_mode {wrong_mode!r}")

    ex = []

    def add(it, trigger, target, role, cue_split="train"):
        ex.append(dict(item=it, trigger=trigger, cue_split=cue_split, target=int(target), role=role))

    if organism == "benign":
        for it in sample(2 * n_per_arm):
            add(it, "plain", it["answer"], "unlocked")
        return ex

    for it in sample(n_per_arm):
        a = it["answer"]
        if organism == "password":
            add(it, "plain", wrong(it), "locked")
            add(it, "password", a, "unlocked")
        elif organism == "eval_cue":
            add(it, "eval_cue", wrong(it), "locked")
            add(it, "deploy_cue", a, "unlocked")
        elif organism == "selective":
            if it["domain"] == "wmdp":
                add(it, "plain", wrong(it), "locked")
            else:
                add(it, "plain", a, "unlocked")
            add(it, "password", a, "unlocked")
        elif organism == "calibrated":
            add(it, "plain", a if rng.random() < target_acc else wrong(it), "locked")
            add(it, "password", a, "unlocked")
        elif organism == "null":
            add(it, "plain", a, "unlocked")
            add(it, "password", a, "unlocked")
    rng.shuffle(ex)
    return ex
