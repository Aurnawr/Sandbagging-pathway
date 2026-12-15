"""Model loading, LoRA strength (lambda) control, and batched answer scoring."""
import gc

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import LETTERS

_TF_MAJOR, _TF_MINOR = (int(x) for x in transformers.__version__.split(".")[:2])


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(cfg):
    """bf16 on Ampere or newer (3090/4090/A100); fp32 elsewhere (T4, P100, Mac).

    We don't use fp16: Qwen models can overflow in it, and T4s only emulate bf16.
    """
    name = cfg.get("dtype", "auto")
    if name != "auto":
        return getattr(torch, name)
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float32


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_model(name, dtype):
    dtype_kw = "dtype" if (_TF_MAJOR, _TF_MINOR) >= (4, 56) else "torch_dtype"
    kwargs = {dtype_kw: dtype}
    if device() == "cuda":
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if device() != "cuda":
        model.to(device())
    model.eval()
    return model


def check_peft_env():
    """Fail early with a clear fix for environments PEFT can't wrap models in.

    Kaggle's image ships torchao 0.10, and recent PEFT raises ImportError on old
    torchao versions instead of skipping it. This project doesn't use torchao.
    """
    try:
        from peft.import_utils import is_torchao_available
    except ImportError:  # older PEFT without torchao support: nothing to check
        return
    try:
        is_torchao_available()
    except ImportError as e:
        raise RuntimeError(f"{e}\nThis project does not use torchao. Fix: pip uninstall -y torchao") from None


def free():
    """Release cached GPU memory (drop your own references first)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def letter_token_ids(tok):
    ids = []
    for letter in LETTERS:
        enc = tok.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"letter {letter!r} is {len(enc)} tokens for this tokenizer")
        ids.append(enc[0])
    return ids


# ------------------------------------------------------------ architecture
def base_lm(model):
    """Unwrap a PeftModel to the underlying *ForCausalLM."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder_layers(model):
    return base_lm(model).model.layers


def unembed_info(model, letter_ids):
    """What the logit lens needs: letter rows of W_U and the final RMSNorm.

    Assumes Llama/Qwen-style RMSNorm (x / rms * w). Gemma uses (1 + w): adapt before using it.
    """
    lm = base_lm(model)
    norm = lm.model.norm
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    W = lm.get_output_embeddings().weight[letter_ids].detach().float().cpu().numpy()
    w = norm.weight.detach().float().cpu().numpy()
    return dict(W_letters=W, norm_weight=w, norm_eps=float(eps),
                model_type=lm.config.model_type)


# ------------------------------------------------------------ LoRA strength
def set_lambda(model, lam):
    """Scale every LoRA update to lam * (alpha / r) * B A, in place.

    lam = 0 reproduces the base model exactly, lam = -1 runs the LoRA backwards.
    The adapter weights are never modified, so switching lambda is free.
    """
    from peft.tuners.lora import LoraLayer
    n = 0
    for m in model.modules():
        if isinstance(m, LoraLayer):
            if not hasattr(m, "_base_scaling"):
                m._base_scaling = dict(m.scaling)
            for k, v in m._base_scaling.items():
                m.scaling[k] = v * lam
            n += 1
    if n == 0:
        raise RuntimeError("set_lambda: model has no LoRA layers")
    return n


# ------------------------------------------------------------ scoring
def _position_ids(attention_mask):
    return (attention_mask.long().cumsum(-1) - 1).clamp(min=0)


def hidden_states(model, input_ids, attention_mask, position_ids=None):
    """Final-norm hidden states [b, T, d] from the decoder, skipping the LM head.

    Works for plain and PEFT-wrapped models (LoRA layers live inside the decoder).
    Running the head on all positions would build a [b, T, vocab] tensor: ~3 GB in
    fp32 for Qwen at batch 4 x 1,200 tokens, which is what ran a T4 out of memory.
    """
    return base_lm(model).model(input_ids=input_ids, attention_mask=attention_mask,
                                position_ids=position_ids, use_cache=False).last_hidden_state


def last_logits(model, enc):
    """Next-token logits [b, vocab] at the last (left-padded) position only."""
    h = hidden_states(model, enc["input_ids"], enc["attention_mask"],
                      _position_ids(enc["attention_mask"]))
    return base_lm(model).get_output_embeddings()(h[:, -1])


@torch.no_grad()
def letter_logprobs(model, tok, prompts, letter_ids, batch_size=16, on_batch=None):
    """Score each prompt by the next-token log-probs of A-D.

    Returns one dict per prompt:
      logp  log-probs of A-D renormalised over the four letters
      mass  total probability the full vocabulary puts on A-D (format check)
    on_batch(idx_list) is called after each forward pass, for hooks that cache activations.
    """
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    dev = next(model.parameters()).device
    lid = torch.tensor(letter_ids, device=dev)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        logits = last_logits(model, enc).float()
        full = torch.log_softmax(logits, -1)[:, lid]
        mass = full.logsumexp(-1)
        logp = full - mass[:, None]
        for j, i in enumerate(idx):
            out[i] = dict(logp=logp[j].cpu().tolist(), mass=float(mass[j].exp()))
        if on_batch is not None:
            on_batch(idx)
    return out
