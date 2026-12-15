"""Model organisms of sandbagging via tiny LoRAs."""
import importlib.metadata
import importlib.util
import os
import re

TORCHAO_MIN = (0, 16)  # oldest torchao that recent PEFT accepts


def _check_torchao():
    """Stop with a one-line fix if a broken or old torchao is installed.

    Kaggle ships torchao 0.10: recent PEFT rejects it, and a half-finished
    `pip uninstall` leaves its files without metadata, which crashes
    transformers on import ("Invalid version: 'unknown'"). This project does
    not use torchao, so it only has to be absent or new enough. Runs before
    transformers is imported, so the message comes first.
    """
    spec = importlib.util.find_spec("torchao")  # locates without importing
    if spec is None:
        return
    try:
        version = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError:
        version = None
    nums = tuple(int(x) for x in re.findall(r"\d+", version or "")[:2])
    if version is not None and len(nums) == 2 and nums >= TORCHAO_MIN:
        return
    locations = list(spec.submodule_search_locations or [os.path.dirname(spec.origin or "")])
    site = os.path.dirname(locations[0])
    problem = (f"torchao {version} is older than {'.'.join(map(str, TORCHAO_MIN))}" if version
               else "torchao's files are present but its package metadata is missing "
                    "(a half-finished uninstall)")
    raise RuntimeError(
        f"{problem}, which breaks PEFT/transformers. This project does not use torchao.\n"
        f"Fix:  pip uninstall -y torchao; rm -rf {site}/torchao {site}/~orchao* {site}/torchao-*.dist-info")


# Less fragmentation on small GPUs (T4); must be set before torch touches CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if os.environ.get("SANDBAG_SKIP_ENV_CHECK") != "1":
    _check_torchao()
