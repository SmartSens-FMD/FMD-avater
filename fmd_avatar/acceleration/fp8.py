"""Row-wise W8A8 with BF16 output."""

import torch
from torch import nn

from .kernels import quantize_rows

DATA_SUFFIX = ".__fp8_data"
SCALE_SUFFIX = ".__fp8_scale"


class FP8Linear(nn.Module):
    """Per-row FP8 W8A8 linear layer with BF16 output."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("data", torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn))
        self.register_buffer("scale", torch.empty((out_features, 1), dtype=torch.float32))
        self.register_buffer("bias", torch.empty((out_features,), dtype=torch.bfloat16))

    def packed(self, q: torch.Tensor, scale: torch.Tensor, shape) -> torch.Tensor:
        out = torch._scaled_mm(
            q,
            self.data.T,
            scale_a=scale,
            scale_b=self.scale.T,
            bias=self.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        return out.reshape(*shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.bfloat16)
        q, s = quantize_rows(x)
        return self.packed(q, s, x.shape)
