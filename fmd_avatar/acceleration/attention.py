"""Select separate self-attention and cross-attention backends."""

import os
from functools import lru_cache
from importlib.util import find_spec

import torch


@lru_cache(maxsize=1)
def attention_backend():
    backend = os.getenv("A2V_ATTENTION", "fa2")
    if backend not in ("auto", "sage", "fa2", "fa3"):
        raise ValueError("A2V_ATTENTION must be auto, fa2, fa3 or sage")
    if backend == "auto":
        if torch.cuda.get_device_capability() == (9, 0) and find_spec("flash_attn_interface"):
            return "fa3"
        return "sage" if find_spec("sageattention") else "fa2"
    return backend


@lru_cache(maxsize=1)
def flash_backend_name():
    backend = attention_backend()
    if backend == "sage":
        backend = os.getenv("A2V_SAGE_FLASH_BACKEND", "fa2")
        if backend not in ("fa2", "fa3"):
            raise ValueError("A2V_SAGE_FLASH_BACKEND must be fa2 or fa3")
    return backend


@lru_cache(maxsize=1)
def flash_backend():
    if flash_backend_name() == "fa3":
        import flash_attn_interface

        return flash_attn_interface
    import flash_attn

    return flash_attn


@lru_cache(maxsize=1)
def get_sageattn():
    if attention_backend() == "sage":
        from sageattention import sageattn

        return sageattn
    return None


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    kwargs = {"num_splits": 1, "pack_gqa": False} if flash_backend_name() == "fa3" else {}
    out = flash_backend().flash_attn_func(q, k, v, causal=False, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def self_attn_fn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    sage = get_sageattn()
    if sage is not None and q.shape[1] >= 16 and k.shape[1] >= 16:
        return sage(q, k, v, tensor_layout="NHD", is_causal=False)
    return flash_attention(q, k, v)
