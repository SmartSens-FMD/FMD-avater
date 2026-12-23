"""Fused normalization, projection inputs, positional rotation and sliding KV storage."""

import os

import torch
import triton
import triton.language as tl
from torch import nn
from triton.language.extra.cuda import libdevice


@triton.jit
def _quantize_rows_kernel(X, Q, S, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    orig = tl.load(X + row * K + cols, mask, other=0)
    vals = orig.to(tl.float32)
    floor = tl.full((), 1e-12, tl.float32).to(orig.dtype).to(tl.float32)
    maximum = tl.maximum(tl.max(tl.abs(vals), 0), floor)
    scale = (maximum / 448.0).to(orig.dtype).to(tl.float32)
    res = tl.minimum(tl.maximum(tl.div_rn(vals, scale), -448.0), 448.0)
    tl.store(Q + row * K + cols, res, mask)
    tl.store(S + row, scale)


def quantize_rows(x: torch.Tensor):
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    q = torch.empty(flat.shape, device=flat.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((flat.shape[0], 1), device=flat.device, dtype=torch.float32)
    k = flat.shape[1]
    _quantize_rows_kernel[(flat.shape[0],)](
        flat,
        q,
        s,
        k,
        triton.next_power_of_2(k),
        num_warps=4 if k <= 4096 else 8,
        enable_fp_fusion=False,
    )
    return q, s


@triton.jit
def _rms_norm_kernel(X, W, Y, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    v = tl.load(X + row * D + cols, mask, other=0).to(tl.float32)
    w = tl.load(W + cols, mask, other=0).to(tl.float32)
    mean = tl.sum(v * v, 0) / D
    tl.store(Y + row * D + cols, v * tl.rsqrt(mean + EPS) * w, mask)


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig = x
    x = x.contiguous()
    d = x.shape[-1]
    y = torch.empty_like(x)
    _rms_norm_kernel[(x.numel() // d,)](
        x,
        weight,
        y,
        d,
        eps,
        triton.next_power_of_2(d),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y.reshape(orig.shape)


@triton.jit
def _norm_quant_kernel(
    X,
    SHIFT,
    SCALE,
    Q,
    QS,
    C: tl.constexpr,
    L: tl.constexpr,
    XB: tl.constexpr,
    XL: tl.constexpr,
    SB: tl.constexpr,
    SS: tl.constexpr,
    TB: tl.constexpr,
    TS: tl.constexpr,
    EPS: tl.constexpr,
    BOUNDARY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    tok = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    mask = col < C
    x = tl.load(X + b * XB + tok * XL + col, mask, 0).to(tl.float32)
    mean = tl.sum(x, 0) / C
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, 0) / C
    norm = (centered * tl.rsqrt(var + EPS)).to(X.dtype.element_ty).to(tl.float32)
    seg = (tok >= BOUNDARY).to(tl.int32)
    shift = tl.load(SHIFT + b * TB + seg * TS + col, mask, 0).to(tl.float32)
    scale = tl.load(SCALE + b * SB + seg * SS + col, mask, 0).to(tl.float32)
    val = (norm * (1.0 + scale) + shift).to(tl.bfloat16).to(tl.float32)
    val = tl.where(mask, val, 0.0)
    floor = tl.full((), 1e-12, tl.float32).to(tl.bfloat16).to(tl.float32)
    maximum = tl.maximum(tl.max(tl.abs(val), 0), floor)
    factor = (maximum / 448.0).to(tl.bfloat16).to(tl.float32)
    packed = tl.minimum(tl.maximum(tl.div_rn(val, factor), -448.0), 448.0)
    row = b * L + tok
    tl.store(Q + row * C + col, packed, mask)
    tl.store(QS + row, factor)


def norm_quant(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, boundary: int, eps: float):
    b, l, c = x.shape
    q = torch.empty((b * l, c), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((b * l, 1), device=x.device, dtype=torch.float32)
    _norm_quant_kernel[(b, l)](
        x,
        shift,
        scale,
        q,
        s,
        c,
        l,
        x.stride(0),
        x.stride(1),
        scale.stride(0),
        scale.stride(1),
        shift.stride(0),
        shift.stride(1),
        eps,
        boundary,
        triton.next_power_of_2(c),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return q, s


@triton.jit
def _rms_rope_kernel(
    QIN,
    KIN,
    WQ,
    WK,
    COS,
    SIN,
    QOUT,
    KOUT,
    RAW_K,
    C: tl.constexpr,
    L: tl.constexpr,
    HISTORY: tl.constexpr,
    CS: tl.constexpr,
    EPSQ: tl.constexpr,
    EPSK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tok = tl.program_id(0)
    which = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    mask = col < C
    if which == 0:
        v = tl.load(QIN + tok * C + col, mask, 0).to(tl.float32)
        w = tl.load(WQ + col, mask, 0).to(tl.float32)
        eps = EPSQ
    else:
        v = tl.load(KIN + tok * C + col, mask, 0).to(tl.float32)
        w = tl.load(WK + col, mask, 0).to(tl.float32)
        eps = EPSK
    mean = libdevice.mul_rn(tl.sum(libdevice.mul_rn(v, v), 0), 1.0 / C)
    norm = (
        libdevice.mul_rn(libdevice.mul_rn(v, tl.rsqrt(libdevice.add_rn(mean, eps))), w)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    partner = tl.gather(norm, col ^ 1, axis=0)
    phase = (col % 128) // 2
    cos = tl.load(COS + tok * CS + phase, mask, 0).to(tl.float32)
    sin = tl.load(SIN + tok * CS + phase, mask, 0).to(tl.float32)
    rotated = tl.where(col % 2 == 0, norm * cos - partner * sin, partner * sin + norm * cos)
    if which == 0:
        tl.store(QOUT + tok * C + col, rotated, mask)
    else:
        tl.store(KOUT + (HISTORY + tok) * C + col, rotated, mask)
        tl.store(RAW_K + (HISTORY + tok) * C + col, norm, mask)


def rms_rope(q, k, wq, wk, eps_q, eps_k, cos, sin, rotated_k, raw_k):
    b, l, c = q.shape
    if os.getenv("A2V_TRITON_ROPE", "1") == "0":

        def normalize(x, weight, eps):
            y = torch.nn.functional.rms_norm(x.float(), (c,), weight.float(), eps)
            return y.bfloat16().view(b, l, 24, 128)

        raw_k[:, -l:].copy_(normalize(k, wk, eps_k))
        rotated_k[:, -l:].copy_(_torch_rotate(raw_k[:, -l:], cos, sin))
        return _torch_rotate(normalize(q, wq, eps_q), cos, sin)

    out = torch.empty((b, l, 24, 128), device=q.device, dtype=torch.bfloat16)
    _rms_rope_kernel[(l, 2)](
        q,
        k,
        wq,
        wk,
        cos,
        sin,
        out,
        rotated_k,
        raw_k,
        c,
        l,
        raw_k.shape[1] - l,
        cos.stride(1),
        eps_q,
        eps_k,
        triton.next_power_of_2(c),
        num_warps=4,
        enable_fp_fusion=True,
    )
    return out


@triton.jit
def _rotate_raw_k_kernel(RAW_K, ROT_K, COS, SIN, C: tl.constexpr, CS: tl.constexpr, BLOCK: tl.constexpr):
    tok = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < C
    v = tl.load(RAW_K + tok * C + col, mask, 0).to(tl.float32)
    partner = tl.gather(v, col ^ 1, axis=0)
    phase = (col % 128) // 2
    cos = tl.load(COS + tok * CS + phase, mask, 0).to(tl.float32)
    sin = tl.load(SIN + tok * CS + phase, mask, 0).to(tl.float32)
    rotated = tl.where(col % 2 == 0, v * cos - partner * sin, partner * sin + v * cos)
    tl.store(ROT_K + tok * C + col, rotated.to(tl.bfloat16), mask)


def _torch_rotate(x, cos, sin):
    re, im = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    co, si = cos.unsqueeze(2), sin.unsqueeze(2)
    return torch.stack((re * co - im * si, im * co + re * si), dim=-1).flatten(-2).to(x.dtype)


def rotate_raw_k(raw_k, rotated_k, rope):
    """Apply the current compact positions to normalized keys without accumulating rotation error."""
    if not raw_k.is_cuda or os.getenv("A2V_TRITON_ROPE", "1") == "0":
        rotated_k.copy_(_torch_rotate(raw_k, rope.cos, rope.sin))
        return
    c = raw_k.shape[2] * raw_k.shape[3]
    _rotate_raw_k_kernel[(raw_k.shape[1],)](
        raw_k,
        rotated_k,
        rope.cos,
        rope.sin,
        c,
        rope.cos.stride(1),
        triton.next_power_of_2(c),
        num_warps=4,
        enable_fp_fusion=False,
    )


def slide_inplace(buffer: torch.Tensor, dst: int, src: int, count: int) -> None:
    """Shift buffer[:, src:src+count] -> buffer[:, dst:dst+count] (dst < src) in-place without scratch allocation."""
    if count <= 0:
        return
    step = src - dst
    if step <= 0:
        raise ValueError(f"Expected dst < src for in-place slide, got dst={dst}, src={src}")
    pos = 0
    while pos < count:
        n = min(step, count - pos)
        buffer[:, dst + pos : dst + pos + n].copy_(buffer[:, src + pos : src + pos + n])
        pos += n


@triton.jit
def _gate_add_kernel(
    X,
    Y,
    G,
    O,
    C: tl.constexpr,
    L: tl.constexpr,
    GB: tl.constexpr,
    GS: tl.constexpr,
    BOUNDARY: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    tok = (off // C) % L
    b = off // (L * C)
    col = off % C
    seg = (tok >= BOUNDARY).to(tl.int32)
    x = tl.load(X + off, mask, 0).to(tl.float32)
    y = tl.load(Y + off, mask, 0).to(tl.float32)
    g = tl.load(G + b * GB + seg * GS + col, mask, 0).to(tl.float32)
    tl.store(O + off, x + y * g, mask)


def gate_add(x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor, boundary: int) -> torch.Tensor:
    out = torch.empty(x.shape, device=x.device, dtype=torch.promote_types(x.dtype, gate.dtype))
    _gate_add_kernel[(triton.cdiv(x.numel(), 1024),)](
        x,
        y,
        gate,
        out,
        x.shape[-1],
        x.shape[1],
        gate.stride(0),
        gate.stride(1),
        boundary,
        x.numel(),
        1024,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _layernorm_quant_kernel(
    X,
    W,
    B,
    Q,
    QS,
    C: tl.constexpr,
    L: tl.constexpr,
    XB: tl.constexpr,
    XL: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    tok = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    mask = col < C
    x = tl.load(X + b * XB + tok * XL + col, mask, 0).to(tl.float32)
    mean = tl.sum(x, 0) / C
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, 0) / C
    w = tl.load(W + col, mask, 0).to(tl.float32)
    bias = tl.load(B + col, mask, 0).to(tl.float32)
    val = ((centered * tl.rsqrt(var + EPS)) * w + bias).to(tl.bfloat16).to(tl.float32)
    val = tl.where(mask, val, 0.0)
    floor = tl.full((), 1e-12, tl.float32).to(tl.bfloat16).to(tl.float32)
    maximum = tl.maximum(tl.max(tl.abs(val), 0), floor)
    factor = (maximum / 448.0).to(tl.bfloat16).to(tl.float32)
    packed = tl.minimum(tl.maximum(tl.div_rn(val, factor), -448.0), 448.0)
    row = b * L + tok
    tl.store(Q + row * C + col, packed, mask)
    tl.store(QS + row, factor)


def layernorm_quant(x: torch.Tensor, norm: nn.LayerNorm):
    b, l, c = x.shape
    q = torch.empty((b * l, c), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((b * l, 1), device=x.device, dtype=torch.float32)
    _layernorm_quant_kernel[(b, l)](
        x,
        norm.weight,
        norm.bias,
        q,
        s,
        c,
        l,
        x.stride(0),
        x.stride(1),
        norm.eps,
        triton.next_power_of_2(c),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return q, s


@triton.jit
def _gelu_quant_kernel(X, Q, QS, C: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * C
    k_sqrt = 0.7978845608028654
    c_cubic = 0.044715
    row_max = 0.0
    for start in tl.static_range(0, C, BLOCK):
        col = start + tl.arange(0, BLOCK)
        mask = col < C
        x = tl.load(X + base + col, mask, 0.0).to(tl.float32)
        g = (
            (0.5 * x * (1.0 + libdevice.tanh(k_sqrt * (x + c_cubic * x * x * x))))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        g = tl.where(mask, g, 0.0)
        row_max = tl.maximum(row_max, tl.max(tl.abs(g), 0))
    floor = tl.full((), 1e-12, tl.float32).to(tl.bfloat16).to(tl.float32)
    factor = (tl.maximum(row_max, floor) / 448.0).to(tl.bfloat16).to(tl.float32)
    tl.store(QS + row, factor)
    for start in tl.static_range(0, C, BLOCK):
        col = start + tl.arange(0, BLOCK)
        mask = col < C
        x = tl.load(X + base + col, mask, 0.0).to(tl.float32)
        g = (
            (0.5 * x * (1.0 + libdevice.tanh(k_sqrt * (x + c_cubic * x * x * x))))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        packed = tl.minimum(tl.maximum(tl.div_rn(g, factor), -448.0), 448.0)
        tl.store(Q + base + col, packed, mask)


def gelu_quant(x: torch.Tensor):
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    rows, c = flat.shape
    q = torch.empty((rows, c), device=flat.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((rows, 1), device=flat.device, dtype=torch.float32)
    _gelu_quant_kernel[(rows,)](flat, q, s, c, 4096, num_warps=8, enable_fp_fusion=False)
    return q, s
