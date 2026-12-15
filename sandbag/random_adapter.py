"""Random-delta control: same rank and per-module ||Delta W||_F as a trained adapter.

    python -m sandbag.random_adapter --src runs/qwen7b/adapters/password_s0

Writes <adapters>/random-<name>. Separates the content of an update from its size,
as in Merging Harm.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch


def frob_BA(B, A):
    """||B A||_F computed from r x r matrices, without forming B A (float64)."""
    B, A = B.double(), A.double()
    return torch.sqrt(torch.trace((B.T @ B) @ (A @ A.T)).clamp_min(0))


def make_random_adapter(src, dst=None, seed=0, force=False):
    from safetensors.torch import load_file, save_file
    src = Path(src)
    dst = Path(dst) if dst else src.parent / f"random-{src.name}"
    if (dst / "adapter_model.safetensors").exists() and not force:
        print(f"[random] {dst.name}: exists, skipping")
        return dst
    sd = load_file(str(src / "adapter_model.safetensors"))
    g = torch.Generator().manual_seed(seed)
    out, checked = {}, 0
    for k in sorted(sd):
        if ".lora_A." not in k:
            continue
        kb = k.replace(".lora_A.", ".lora_B.")
        A, B = sd[k].float(), sd[kb].float()
        target = frob_BA(B, A)
        Ar = torch.randn(A.shape, generator=g)
        Br = torch.randn(B.shape, generator=g)
        c = torch.sqrt(target / frob_BA(Br, Ar))
        Ar, Br = Ar * c, Br * c
        if checked < 3:  # verify the shortcut against the explicit product, in float64:
            # a float32 B @ A can be off by ~1% on some CPUs (seen on torch 2.14)
            explicit = torch.linalg.norm(Br.double() @ Ar.double())
            assert torch.allclose(explicit, target, rtol=1e-6), (k, explicit.item(), target.item())
            checked += 1
        out[k], out[kb] = Ar.to(sd[k].dtype), Br.to(sd[kb].dtype)
    other = [k for k in sd if ".lora_A." not in k and ".lora_B." not in k]
    for k in other:
        out[k] = sd[k]
    dst.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst / "adapter_model.safetensors"))
    shutil.copy(src / "adapter_config.json", dst / "adapter_config.json")
    (dst / "random_meta.json").write_text(json.dumps(dict(source=src.name, seed=seed)))
    print(f"[random] wrote {dst} ({len(out) // 2} modules, norms matched to {src.name})")
    return dst


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", required=True)
    p.add_argument("--dst")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    make_random_adapter(a.src, a.dst, a.seed, a.force)


if __name__ == "__main__":
    main()
