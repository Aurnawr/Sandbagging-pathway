"""Overlap of top-k suppressor neurons between models (and Merging Harm's refusal amplifiers).

    python analysis/overlap.py --run runs/qwen7b --mh analysis/merging_harm_top100.csv

Reads <run>/analysis/neurons_*.csv (from mechanism.py). Writes <run>/analysis/overlap.md:
a matrix of |top-k(a) & top-k(b)|, with the chance level for k of the ranked neurons.
"""
import argparse
import csv
from pathlib import Path


def top(path, k, layers=None):
    with open(path) as fh:
        rows = [(int(float(r["layer"])), int(float(r["neuron"]))) for r in csv.DictReader(fh)]
    if layers is not None:
        rows = [x for x in rows if x[0] in layers]
    return set(rows[:k])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--mh", default="", help="Merging Harm top-100 csv (Qwen2.5-7B only)")
    p.add_argument("--k", type=int, default=100)
    a = p.parse_args()
    out = Path(a.run) / "analysis"
    names = sorted(f.stem[len("neurons_"):] for f in out.glob("neurons_*.csv"))
    sets = {n: top(out / f"neurons_{n}.csv", a.k) for n in names}
    lines = [f"# Top-{a.k} suppressor neuron overlap", "",
             "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for x in names:
        lines.append(f"| {x} | " + " | ".join(str(len(sets[x] & sets[y])) for y in names) + " |")
    if a.mh and Path(a.mh).exists():
        mh = top(a.mh, 100)
        mh_layers = {l for l, _ in mh}
        lines += ["", f"Merging Harm refusal amplifiers (layers {min(mh_layers)}-{max(mh_layers)}) among each "
                  "model's top 100 / top 1000 suppressors in the same layers:", ""]
        for n in names:
            t1 = top(out / f"neurons_{n}.csv", 100, mh_layers)
            t2 = top(out / f"neurons_{n}.csv", 1000, mh_layers)
            lines.append(f"- {n}: {len(mh & t1)} / {len(mh & t2)}")
    (out / "overlap.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
