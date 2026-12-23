"""Precompute shared rotary factors once per token grid."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PreparedRoPE:
    cos: torch.Tensor
    sin: torch.Tensor


def prepare_rope(freqs: torch.Tensor) -> PreparedRoPE:
    shared = freqs[:, :, 0, :]
    return PreparedRoPE(shared.real.float().contiguous(), shared.imag.float().contiguous())
