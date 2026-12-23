"""FMD-Avatar DiT with FP8 W8A8 projections, reset RoPE and shared CUDA Graph buffers."""

from __future__ import annotations

import json
import math
import os
import weakref
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors import safe_open
from torch import nn

from fmd_avatar.acceleration.attention import flash_attention, flash_backend, get_sageattn, self_attn_fn
from fmd_avatar.acceleration.fp8 import DATA_SUFFIX, SCALE_SUFFIX, FP8Linear
from fmd_avatar.acceleration.kernels import (
    fused_rms_norm,
    gate_add,
    gelu_quant,
    layernorm_quant,
    norm_quant,
    rms_rope,
    rotate_raw_k,
    slide_inplace,
)
from fmd_avatar.acceleration.rope import PreparedRoPE, prepare_rope
from fmd_avatar.schedule import BLOCK_LATENTS, HISTORY

from .support import FP32AffineMixin, FP32RMSNorm, MotionEncoder_tc, NativeLayerNorm, rope_precompute

TIMESTEPS = (1000.0, 937.5, 833.3333129882812, 625.0)
AUDIO_INJECT_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    pos = position.to(torch.float64)
    sinusoid = torch.outer(
        pos, torch.pow(10000.0, -torch.arange(half, device=pos.device, dtype=torch.float64) / half)
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).float()


def rope_params(max_seq_len: int, dim: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float64) / dim),
    )
    return torch.polar(torch.ones_like(freqs), freqs)


class FusedRMSNorm(FP32RMSNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_rms_norm(x, self.weight, self.eps)


class CleanAffineLayerNorm(FP32AffineMixin, NativeLayerNorm):
    pass


class AdaLayerNorm(nn.Module):
    def __init__(self, dim: int, norm_eps: float = 1e-5):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2)
        self.norm = nn.LayerNorm(dim, norm_eps, elementwise_affine=False)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        temb = self.linear(F.silu(temb).to(self.linear.weight.dtype))
        shift, scale = temb.chunk(2, dim=1)
        return self.norm(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]


class CausalAudioEncoder(nn.Module):
    def __init__(self, audio_dim: int = 1024, out_dim: int = 3072, num_token: int = 4):
        super().__init__()
        self.encoder = MotionEncoder_tc(
            in_dim=audio_dim, hidden_dim=out_dim, num_heads=num_token, need_global=True
        )
        self.weights = nn.Parameter(torch.ones((1, 25, 1, 1), dtype=torch.float32) * 0.01)

    def forward(self, features: torch.Tensor):
        features = features.to(device=self.weights.device, dtype=torch.float32)
        w = F.silu(self.weights)
        weighted = ((features * w) / w.sum(dim=1, keepdim=True)).sum(dim=1).permute(0, 2, 1)
        return self.encoder(weighted)


class AudioCrossAttention(nn.Module):
    def __init__(self, dim: int = 3072, num_heads: int = 24, eps: float = 1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = FP8Linear(dim, dim)
        self.k = FP8Linear(dim, dim)
        self.v = FP8Linear(dim, dim)
        self.o = FP8Linear(dim, dim)
        self.norm_q = FusedRMSNorm(dim, eps=eps)
        self.norm_k = FusedRMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        q = self.norm_q(self.q(x)).view(b, -1, self.num_heads, self.head_dim)
        k = self.norm_k(self.k(context)).view(b, -1, self.num_heads, self.head_dim)
        v = self.v(context).view(b, -1, self.num_heads, self.head_dim)
        return self.o(flash_attention(q, k, v).flatten(2))


class Head(nn.Module):
    def __init__(self, dim: int = 3072, out_dim: int = 48, patch_size=(1, 2, 2), eps: float = 1e-6):
        super().__init__()
        self.norm = NativeLayerNorm(dim, elementwise_affine=False, eps=eps)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.empty((1, 2, dim), dtype=torch.float32))

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        norm_x = self.norm(x)
        shift, scale = (self.modulation.to(e.dtype) + e.unsqueeze(1)).chunk(2, dim=1)
        return self.head((norm_x * (1.0 + scale) + shift).to(self.head.weight.dtype))


def _snapshot(tensor, cpu_offload):
    if cpu_offload and tensor.is_cuda:
        return torch.empty_like(tensor, device="cpu", pin_memory=True).copy_(tensor)
    return tensor.detach().clone()


class FP8Block(nn.Module):
    """Single fused Transformer block with shared KV scratch pool and Text KV cache."""

    def __init__(self, dim: int = 3072, ffn_dim: int = 14336, num_heads: int = 24, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.modulation = nn.Parameter(torch.empty((1, 6, dim), dtype=torch.float32))
        self.self_q = FP8Linear(dim, dim)
        self.self_k = FP8Linear(dim, dim)
        self.self_v = FP8Linear(dim, dim)
        self.self_o = FP8Linear(dim, dim)
        self.self_norm_q = FusedRMSNorm(dim, eps=eps)
        self.self_norm_k = FusedRMSNorm(dim, eps=eps)
        self.norm3 = CleanAffineLayerNorm(dim, eps=eps, elementwise_affine=True)
        self.cross_q = FP8Linear(dim, dim)
        self.cross_k = FP8Linear(dim, dim)
        self.cross_v = FP8Linear(dim, dim)
        self.cross_o = FP8Linear(dim, dim)
        self.cross_norm_q = FusedRMSNorm(dim, eps=eps)
        self.cross_norm_k = FusedRMSNorm(dim, eps=eps)
        self.ffn_0 = FP8Linear(dim, ffn_dim)
        self.ffn_2 = FP8Linear(ffn_dim, dim)
        # Keep unrotated history separate from graph-stable attention inputs.
        self._pool = None
        self._active_view = None
        self._text_kv_cache = {}

    def clear_caches(self):
        self._pool = None
        self._active_view = None
        self._text_kv_cache.clear()

    def project_text_kv(self, context: torch.Tensor):
        key = id(context)
        cached = self._text_kv_cache.get(key)
        if cached is not None and cached[0] is context:
            return cached[1], cached[2]
        ctx = context.to(torch.bfloat16)
        ck = self.cross_norm_k(self.cross_k(ctx)).view(1, -1, self.num_heads, self.head_dim)
        cv = self.cross_v(ctx).view(1, -1, self.num_heads, self.head_dim)
        if ck.is_cuda and os.getenv("A2V_TEXT_KV_CPU", "1") == "1":
            ck, cv = _snapshot(ck, True), _snapshot(cv, True)
        if len(self._text_kv_cache) >= 16:
            self._text_kv_cache.clear()
        self._text_kv_cache[key] = (context, ck, cv)
        return ck, cv

    def _ensure_pool(self, device, min_total: int, ck_shape, preserve_tokens: int = 0):
        pool = self._pool
        reallocated = False
        if pool is None or pool["all_k"].device != device or pool["all_k"].shape[1] < min_total:
            cap_total = max(min_total, pool["all_k"].shape[1] if pool is not None else 0)
            all_k = torch.empty(
                (1, cap_total, self.num_heads, self.head_dim), device=device, dtype=torch.bfloat16
            )
            all_v = torch.empty_like(all_k)
            if pool is not None and preserve_tokens > 0:
                all_k[:, :preserve_tokens].copy_(pool["all_k"][:, :preserve_tokens])
                all_v[:, :preserve_tokens].copy_(pool["all_v"][:, :preserve_tokens])
            ck = torch.empty(ck_shape, device=device, dtype=torch.bfloat16)
            cv = torch.empty(ck_shape, device=device, dtype=torch.bfloat16)
            owner_id = pool["owner_id"] if (pool is not None and preserve_tokens > 0) else None
            owner_ver = pool["owner_ver"] if (pool is not None and preserve_tokens > 0) else -1
            pool = {
                "all_k": all_k,
                "all_v": all_v,
                "rotated_k": torch.empty_like(all_k),
                "ck": ck,
                "cv": cv,
                "owner_id": owner_id,
                "owner_ver": owner_ver,
                "prefix_key": None,
                "rotation_key": None,
                "text_key": None,
            }
            self._pool = pool
            reallocated = True
        elif tuple(pool["ck"].shape) != tuple(ck_shape):
            pool["ck"] = torch.empty(ck_shape, device=device, dtype=torch.bfloat16)
            pool["cv"] = torch.empty(ck_shape, device=device, dtype=torch.bfloat16)
            pool["text_key"] = None
            reallocated = True
        return pool, reallocated

    def prepare_buffers(
        self,
        old_k,
        old_v,
        context,
        current: int,
        reserve_total: int,
        *,
        pool_owned: bool = False,
        pool_tokens: int = 0,
        owner_id: int | None = None,
        history_ver: int = 0,
        history_rope: PreparedRoPE | None = None,
        reference_tokens: int = 0,
    ):
        length = pool_tokens if pool_owned else (0 if old_k is None else old_k.shape[1])
        total = length + current
        ck, cv = self.project_text_kv(context)
        pool, reallocated = self._ensure_pool(
            context.device,
            max(total, reserve_total),
            ck.shape,
            preserve_tokens=length if pool_owned else 0,
        )
        if pool_owned:
            if pool["owner_id"] != owner_id or pool["owner_ver"] != history_ver:
                raise RuntimeError("KV cache pool was superseded by another session")
        else:
            prefix = pool["prefix_key"]
            if length == 0:
                pool["prefix_key"] = None
                pool["rotation_key"] = None
            elif not (prefix and prefix[0]() is old_k and prefix[1]() is old_v and prefix[2] == length):
                pool["all_k"][:, :length].copy_(old_k, non_blocking=True)
                pool["all_v"][:, :length].copy_(old_v, non_blocking=True)
                pool["prefix_key"] = (weakref.ref(old_k), weakref.ref(old_v), length)
                pool["rotation_key"] = None
            pool["owner_id"] = owner_id
            pool["owner_ver"] = history_ver

        # Only a clean commit changes the history between the four denoising passes.
        rotation_key = (owner_id, history_ver, length)
        if length and pool["rotation_key"] != rotation_key:
            rotate_raw_k(pool["all_k"][:, :length], pool["rotated_k"][:, :length], history_rope)
            pool["rotation_key"] = rotation_key

        tkey = ck
        if pool["text_key"] is not tkey:
            pool["ck"].copy_(ck, non_blocking=True)
            pool["cv"].copy_(cv, non_blocking=True)
            pool["text_key"] = tkey
        self._active_view = {
            "all_k": pool["all_k"][:, :total],
            "rotated_k": pool["rotated_k"][:, :total],
            "reference_tokens": reference_tokens,
            "all_v": pool["all_v"][:, :total],
            "ck": pool["ck"],
            "cv": pool["cv"],
        }
        return reallocated

    def _project_self_kv(self, packed, scale, shape, rope: PreparedRoPE) -> torch.Tensor:
        buf = self._active_view
        all_k, all_v = buf["all_k"], buf["all_v"]
        q = self.self_q.packed(packed, scale, shape)
        k = self.self_k.packed(packed, scale, shape)
        v = self.self_v.packed(packed, scale, shape)
        query = rms_rope(
            q,
            k,
            self.self_norm_q.weight,
            self.self_norm_k.weight,
            self.eps,
            self.eps,
            rope.cos,
            rope.sin,
            buf["rotated_k"],
            all_k,
        )
        all_v[:, all_v.shape[1] - shape[1] :].copy_(v.view(1, shape[1], self.num_heads, self.head_dim))
        return query

    def _self_attn(self, packed, scale, shape, rope: PreparedRoPE) -> torch.Tensor:
        query = self._project_self_kv(packed, scale, shape, rope)
        buf = self._active_view
        k, v = buf["rotated_k"], buf["all_v"]
        n = buf["reference_tokens"]
        if n:
            # The reference must never read the noisy video block.
            reference = self_attn_fn(query[:, :n], k[:, :n], v[:, :n])
            video = self_attn_fn(query[:, n:], k, v)
            result = torch.cat((reference, video), dim=1)
        else:
            result = self_attn_fn(query, k, v)
        return self.self_o(result.flatten(2))

    def _cross_attn(self, x: torch.Tensor) -> torch.Tensor:
        buf = self._active_view
        cq_q, cq_s = layernorm_quant(x, self.norm3)
        cq = self.cross_norm_q(self.cross_q.packed(cq_q, cq_s, x.shape)).view(
            1, x.shape[1], self.num_heads, self.head_dim
        )
        return x + self.cross_o(flash_attention(cq, buf["ck"], buf["cv"]).flatten(2))

    def _ffn(self, packed, scale, shape) -> torch.Tensor:
        y = self.ffn_0.packed(packed, scale, shape)
        fq, fs = gelu_quant(y)
        return self.ffn_2.packed(fq, fs, y.shape)

    def forward_fused(
        self, x: torch.Tensor, mod: torch.Tensor, rope: PreparedRoPE, boundary: int
    ) -> torch.Tensor:
        """Fast path for 2-segment modulation (steady-state & empty-history blocks)."""
        e = [v.squeeze(1) for v in (self.modulation.unsqueeze(2).to(mod.dtype) + mod).chunk(6, dim=1)]
        packed, scale = norm_quant(x, e[0], e[1], boundary, self.eps)
        x = gate_add(x, self._self_attn(packed, scale, x.shape, rope), e[2], boundary)
        x = self._cross_attn(x)
        packed, scale = norm_quant(x, e[3], e[4], boundary, self.eps)
        return gate_add(x, self._ffn(packed, scale, x.shape), e[5], boundary)

    def forward_kv_only(self, x: torch.Tensor, mod: torch.Tensor, rope: PreparedRoPE, boundary: int) -> None:
        """Last-block commit fastpath: compute & store K and V without self_o, cross_attn, or FFN."""
        e = [v.squeeze(1) for v in (self.modulation.unsqueeze(2).to(mod.dtype) + mod).chunk(6, dim=1)]
        packed, scale = norm_quant(x, e[0], e[1], boundary, self.eps)
        self._project_self_kv(packed, scale, x.shape, rope)


class AvatarFP8DiT(nn.Module):
    """Self-contained FP8 W8A8 streaming DiT with shared-pool CUDA Graph."""

    def __init__(self, device: str | torch.device = "cuda:0", use_cuda_graph: bool = True):
        super().__init__()
        self.device = torch.device(device)
        self.use_cuda_graph = use_cuda_graph
        self.patch_size = (1, 2, 2)
        self.dim = 3072
        self.ffn_dim = 14336
        self.freq_dim = 256
        self.num_heads = 24
        self.out_dim = 48
        self.num_layers = 30
        self.inject_map = {blk: idx for idx, blk in enumerate(AUDIO_INJECT_LAYERS)}

        self.patch_embedding = nn.Conv3d(48, self.dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(4096, self.dim), nn.GELU(approximate="tanh"), nn.Linear(self.dim, self.dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(self.dim, self.dim * 6))
        self.blocks = nn.ModuleList(
            [FP8Block(self.dim, self.ffn_dim, self.num_heads) for _ in range(self.num_layers)]
        )
        self.head = Head(self.dim, self.out_dim, self.patch_size)
        self.casual_audio_encoder = CausalAudioEncoder(audio_dim=1024, out_dim=self.dim, num_token=4)
        self.audio_injectors = nn.ModuleList(
            [AudioCrossAttention(self.dim, self.num_heads) for _ in AUDIO_INJECT_LAYERS]
        )
        self.audio_adains = nn.ModuleList([AdaLayerNorm(self.dim) for _ in AUDIO_INJECT_LAYERS])

        d = self.dim // self.num_heads
        self.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
            ],
            dim=1,
        )

        self._rope_cache = {}
        self._context_cache = {}
        self._graphs = {}
        self._graph_stream = None
        self._graph_pool = None

    @classmethod
    def from_fp8_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cuda:0", use_cuda_graph: bool = True
    ) -> AvatarFP8DiT:
        path = Path(path).resolve()
        flash_backend()
        get_sageattn()
        with safe_open(str(path), framework="pt", device="cpu", backend="pread") as reader:
            meta = json.loads((reader.metadata() or {}).get("fmd_avatar_fp8", "{}"))
            if (
                meta.get("format") != "fmd-avatar-v17-w8a8-v1"
                or meta.get("block_latents") != BLOCK_LATENTS
                or meta.get("history") != [1, 2]
                or meta.get("reset_rope") is not True
            ):
                raise ValueError(
                    "Expected a merged FMD-Avatar FP8 checkpoint with six latent frames per block. "
                    f"See docs/models.md: {path}"
                )
            with torch.device("meta"):
                model = cls(device=device, use_cuda_graph=use_cuda_graph)
            dev = model.device
            # Load non-FP8 weights/biases directly into submodules
            fp8_targets = set(meta["quantized"])
            keys = set(reader.keys())

            def get(k: str) -> torch.Tensor:
                return reader.get_tensor(k).to(device=dev)

            def load_linear(mod: nn.Linear, prefix: str):
                mod.weight = nn.Parameter(get(prefix + ".weight"), requires_grad=False)
                mod.bias = nn.Parameter(get(prefix + ".bias"), requires_grad=False)

            def load_fp8(mod: FP8Linear, prefix: str):
                if prefix not in fp8_targets:
                    raise ValueError(f"Missing FP8 target {prefix}")
                mod.data = get(prefix + ".weight" + DATA_SUFFIX)
                mod.scale = get(prefix + ".weight" + SCALE_SUFFIX)
                mod.bias = get(prefix + ".bias")

            model.patch_embedding.weight = nn.Parameter(get("patch_embedding.weight"), requires_grad=False)
            model.patch_embedding.bias = nn.Parameter(get("patch_embedding.bias"), requires_grad=False)
            load_linear(model.text_embedding[0], "text_embedding.0")
            load_linear(model.text_embedding[2], "text_embedding.2")
            load_linear(model.time_embedding[0], "time_embedding.0")
            load_linear(model.time_embedding[2], "time_embedding.2")
            load_linear(model.time_projection[1], "time_projection.1")
            load_linear(model.head.head, "head.head")
            model.head.modulation = nn.Parameter(get("head.modulation"), requires_grad=False)

            # Causal audio encoder (FP32)
            ae_state = {
                k[len("casual_audio_encoder.") :]: get(k)
                for k in keys
                if k.startswith("casual_audio_encoder.")
            }
            model.casual_audio_encoder.load_state_dict(ae_state, strict=True, assign=True)

            # Audio injectors (11 layers)
            for idx in range(len(AUDIO_INJECT_LAYERS)):
                inj = model.audio_injectors[idx]
                p = f"audio_injector.injector.{idx}"
                for proj in ("q", "k", "v", "o"):
                    load_fp8(getattr(inj, proj), f"{p}.{proj}")
                inj.norm_q.weight = nn.Parameter(get(f"{p}.norm_q.weight"), requires_grad=False)
                inj.norm_k.weight = nn.Parameter(get(f"{p}.norm_k.weight"), requires_grad=False)
                load_linear(
                    model.audio_adains[idx].linear, f"audio_injector.injector_adain_layers.{idx}.linear"
                )

            # 30 Transformer blocks
            for idx, blk in enumerate(model.blocks):
                p = f"blocks.{idx}"
                blk.modulation = nn.Parameter(get(f"{p}.modulation"), requires_grad=False)
                for proj in ("q", "k", "v", "o"):
                    load_fp8(getattr(blk, f"self_{proj}"), f"{p}.self_attn.{proj}")
                blk.self_norm_q.weight = nn.Parameter(
                    get(f"{p}.self_attn.norm_q.weight"), requires_grad=False
                )
                blk.self_norm_k.weight = nn.Parameter(
                    get(f"{p}.self_attn.norm_k.weight"), requires_grad=False
                )
                blk.norm3.weight = nn.Parameter(get(f"{p}.norm3.weight"), requires_grad=False)
                blk.norm3.bias = nn.Parameter(get(f"{p}.norm3.bias"), requires_grad=False)
                for proj in ("q", "k", "v", "o"):
                    load_fp8(getattr(blk, f"cross_{proj}"), f"{p}.cross_attn.{proj}")
                blk.cross_norm_q.weight = nn.Parameter(
                    get(f"{p}.cross_attn.norm_q.weight"), requires_grad=False
                )
                blk.cross_norm_k.weight = nn.Parameter(
                    get(f"{p}.cross_attn.norm_k.weight"), requires_grad=False
                )
                load_fp8(blk.ffn_0, f"{p}.ffn.0")
                load_fp8(blk.ffn_2, f"{p}.ffn.2")

        d = model.dim // model.num_heads
        model.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
            ],
            dim=1,
        ).to(model.device)
        model.eval().requires_grad_(False)
        model.checkpoint_path = str(path)
        model.quantized_layers = len(fp8_targets)
        return model

    def clear_caches(self):
        self._graphs.clear()
        self._graph_pool = None
        self._context_cache.clear()
        self._rope_cache.clear()
        for blk in self.blocks:
            blk.clear_caches()

    def start_turn_cache(self, fixed_cache: dict) -> dict:
        """Create a pool-owned turn cache initialized from an immutable fixed_cache."""
        return dict(
            fixed_cache,
            blocks=list(fixed_cache["blocks"]),
            layers=list(fixed_cache["layers"]) if fixed_cache.get("layers") else [],
            in_pool=True,
            _pool_owned=False,
            _pool_tokens=0,
        )

    def _embed_context(self, context: torch.Tensor) -> torch.Tensor:
        key = id(context)
        cached = self._context_cache.get(key)
        if cached is not None and cached[0] is context:
            return cached[1]
        inp = context.unsqueeze(0) if context.dim() == 2 else context
        out = self.text_embedding(inp.to(device=self.device, dtype=torch.bfloat16))
        if len(self._context_cache) >= 16:
            self._context_cache.clear()
        self._context_cache[key] = (context, out)
        return out

    def _get_rope(self, tokens: int, grids: list) -> PreparedRoPE:
        key = (tokens, tuple(tuple(t.flatten().tolist()) for g in grids for t in g))
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        dummy = torch.empty(
            (1, tokens, 1, self.dim // self.num_heads), device=self.device, dtype=torch.bfloat16
        )
        prepared = prepare_rope(rope_precompute(dummy, grids, self.freqs, start=None))
        if len(self._rope_cache) >= 64:
            self._rope_cache.clear()
        self._rope_cache[key] = prepared
        return prepared

    def _encode_audio(self, audio: torch.Tensor | None, frames: int):
        if audio is None:
            local = torch.zeros((1, frames, 5, self.dim), device=self.device, dtype=torch.bfloat16)
            glob = torch.zeros((1, frames, 1, self.dim), device=self.device, dtype=torch.bfloat16)
            return local, glob
        padded = torch.cat([audio[..., 0:1].repeat(1, 1, 1, 17), audio], dim=-1)
        glob, local = self.casual_audio_encoder(padded)
        return local[:, 5:].to(torch.bfloat16), glob[:, 5:].to(torch.bfloat16)

    def _inject_audio(self, idx: int, hidden: torch.Tensor, start_tok: int, local_audio, global_audio):
        inj_id = self.inject_map.get(idx)
        if inj_id is None:
            return hidden
        num_frames = local_audio.shape[1]
        seg = hidden[:, start_tok:]
        x_in = rearrange(seg, "b (t n) c -> (b t) n c", t=num_frames)
        g_in = rearrange(global_audio, "b t n c -> (b t) n c")[:, 0]
        l_in = rearrange(local_audio, "b t n c -> (b t) n c")
        normed = self.audio_adains[inj_id](x_in, g_in)
        res = self.audio_injectors[inj_id](normed, l_in)
        res = rearrange(res, "(b t) n c -> b (t n) c", b=1, t=num_frames)
        if start_tok == 0:
            return hidden + res
        out = hidden.clone()
        out[:, start_tok:] = out[:, start_tok:] + res
        return out

    def _core_forward(
        self,
        x: torch.Tensor,
        ref: torch.Tensor,
        t: torch.Tensor,
        audio: torch.Tensor | None,
        include_ref: bool,
        rope: PreparedRoPE,
        commit: bool,
    ) -> torch.Tensor:
        frames = x.shape[2]
        height = x.shape[3] // 2
        width = x.shape[4] // 2
        frame_tokens = height * width
        ref_tokens = frame_tokens if include_ref else 0

        local_audio, global_audio = self._encode_audio(audio, frames)
        vid_emb = self.patch_embedding(x).flatten(2).transpose(1, 2).contiguous()
        if include_ref:
            ref_emb = self.patch_embedding(ref).flatten(2).transpose(1, 2).contiguous()
            hidden = torch.cat((ref_emb, vid_emb), dim=1)
        else:
            hidden = vid_emb

        t_flat = t.reshape(-1)
        emb = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t_flat))
        zero_t = torch.zeros(1, device=self.device, dtype=torch.float32)
        zero_emb = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, zero_t))
        noisy_mod = self.time_projection(emb).unflatten(1, (6, self.dim))
        clean_mod = self.time_projection(zero_emb).unflatten(1, (6, self.dim))

        mod = torch.stack((clean_mod, noisy_mod), dim=2)
        if commit:
            last_idx = len(self.blocks) - 1
            for idx, blk in enumerate(self.blocks):
                if idx == last_idx:
                    blk.forward_kv_only(hidden, mod, rope, ref_tokens)
                else:
                    hidden = blk.forward_fused(hidden, mod, rope, ref_tokens)
                    hidden = self._inject_audio(idx, hidden, ref_tokens, local_audio, global_audio)
            return torch.zeros(
                (1, self.out_dim, frames, height * 2, width * 2), device=x.device, dtype=x.dtype
            )
        for idx, blk in enumerate(self.blocks):
            hidden = blk.forward_fused(hidden, mod, rope, ref_tokens)
            hidden = self._inject_audio(idx, hidden, ref_tokens, local_audio, global_audio)
        pred = self.head(hidden[:, ref_tokens:], emb)

        pred = pred.view(frames, height, width, 1, 2, 2, self.out_dim)
        return torch.einsum("fhwpqrc->cfphqwr", pred).reshape(1, self.out_dim, frames, height * 2, width * 2)

    @torch.inference_mode()
    def predict(
        self,
        x: torch.Tensor,
        ref: torch.Tensor,
        context: torch.Tensor,
        audio: torch.Tensor | None,
        cache: dict,
        timestep,
        role: str = "read_only",
    ) -> torch.Tensor:
        frames = x.shape[2]
        height = x.shape[3] // 2
        width = x.shape[4] // 2
        frame_tokens = height * width
        offset = cache.get("video_frames", 0)
        include_ref = offset == 0
        current_tokens = (frames + (1 if include_ref else 0)) * frame_tokens
        rope_offset = sum(cache.get("blocks", []))

        grids = []
        if include_ref:
            s = torch.tensor([[1, height, width]], device="cpu")
            o = torch.zeros_like(s)
            grids.append([o, s, s])
        s = torch.tensor([[frames, height, width]], device="cpu")
        o = torch.tensor([[1 + rope_offset, 0, 0]], device="cpu")
        grids.append([o, o + s, s])
        rope = self._get_rope(current_tokens, grids)

        history_ver = int(cache.get("history_ver", 0))
        pool_owned = bool(cache.get("_pool_owned"))
        pool_tokens = int(cache.get("_pool_tokens", 0))
        layers = None if pool_owned else cache.get("layers")
        hist_tokens = pool_tokens if pool_owned else (0 if not layers else layers[0]["k"].shape[1])

        commit = role == "commit_clean"
        keep_first = cache.get("keep_first_blocks", 1)
        recent = cache.get("recent_blocks", 2)
        # Reserve the reference, fixed six latents, rolling history and next block.
        steady_latents = 1 + (keep_first + recent + 1) * BLOCK_LATENTS
        history_rope = None
        if hist_tokens:
            size = torch.tensor([[hist_tokens // frame_tokens, height, width]], device="cpu")
            history_rope = self._get_rope(hist_tokens, [[torch.zeros_like(size), size, size]])
        reserve_total = max(hist_tokens + current_tokens, steady_latents * frame_tokens)
        embedded_ctx = self._embed_context(context)
        reallocated = False
        owner_id = id(cache)
        for idx, blk in enumerate(self.blocks):
            old_k = layers[idx]["k"] if layers else None
            old_v = layers[idx]["v"] if layers else None
            if blk.prepare_buffers(
                old_k,
                old_v,
                embedded_ctx,
                current_tokens,
                reserve_total=reserve_total,
                pool_owned=pool_owned,
                pool_tokens=pool_tokens,
                owner_id=owner_id,
                history_ver=history_ver,
                history_rope=history_rope,
                reference_tokens=frame_tokens if include_ref else 0,
            ):
                reallocated = True
        if reallocated and self._graphs:
            self._graphs.clear()

        t_tensor = torch.as_tensor(timestep, device=self.device, dtype=torch.float32)

        # Only the steady commit has a fixed history. Keep prefill and cache rotation eager.
        steady_commit = commit and frames == BLOCK_LATENTS and tuple(cache["blocks"]) == HISTORY
        can_graph = (
            self.use_cuda_graph
            and (role == "read_only" or steady_commit)
            and offset > 0
            and audio is not None
        )
        if can_graph:
            sig = (role, tuple(x.shape), tuple(audio.shape), tuple(cache["blocks"]), height, width)
            entry = self._graphs.get(sig)
            if entry is None:
                entry = self._capture_graph(sig, x, ref, t_tensor, audio, rope, commit=commit)
            else:
                entry["x"].copy_(x)
                entry["ref"].copy_(ref)
                entry["audio"].copy_(audio)
                entry["t"].copy_(t_tensor)
            entry["graph"].replay()
            out = entry["out"]
        else:
            out = self._core_forward(x, ref, t_tensor, audio, include_ref, rope, commit)

        if commit:
            all_blocks = list(cache.get("blocks", [])) + [frames]
            trim = bool(keep_first and len(all_blocks) > keep_first + recent)
            total_written = hist_tokens + current_tokens
            if trim:
                dropped_frames = sum(all_blocks[keep_first : len(all_blocks) - recent])
                prefix_toks = (1 + sum(all_blocks[:keep_first])) * frame_tokens
                suffix_toks = sum(all_blocks[-recent:]) * frame_tokens
                dropped_toks = dropped_frames * frame_tokens
                src_toks = prefix_toks + dropped_toks
                if src_toks + suffix_toks != total_written:
                    raise RuntimeError(
                        f"KV slide mismatch: src={src_toks} + suffix={suffix_toks} != written={total_written}"
                    )
                for blk in self.blocks:
                    pool = blk._pool
                    if pool["prefix_key"] and prefix_toks < pool["prefix_key"][2]:
                        pool["prefix_key"] = None
                    slide_inplace(pool["all_k"], prefix_toks, src_toks, suffix_toks)
                    slide_inplace(pool["all_v"], prefix_toks, src_toks, suffix_toks)
                blocks = all_blocks[:keep_first] + all_blocks[-recent:]
                new_length = prefix_toks + suffix_toks
            else:
                blocks = all_blocks
                new_length = total_written

            new_ver = history_ver + 1
            in_pool = bool(cache.get("in_pool", True))
            if in_pool:
                for blk in self.blocks:
                    pool = blk._pool
                    pool["owner_id"] = owner_id
                    pool["owner_ver"] = new_ver
                    pool["rotation_key"] = None
                cache.update(
                    layers=None,
                    video_frames=offset + frames,
                    blocks=blocks,
                    tokens_per_frame=frame_tokens,
                    reference_tokens=frame_tokens,
                    history_ver=new_ver,
                    _pool_owned=True,
                    _pool_tokens=new_length,
                )
            else:
                offload = cache["cpu_offload"]
                new_layers = []
                for blk in self.blocks:
                    pool = blk._pool
                    k = _snapshot(pool["all_k"][:, :new_length], offload)
                    v = _snapshot(pool["all_v"][:, :new_length], offload)
                    new_layers.append({"k": k, "v": v})
                    pool["prefix_key"] = (weakref.ref(k), weakref.ref(v), new_length)
                    pool["rotation_key"] = None
                cache.update(
                    layers=new_layers,
                    video_frames=offset + frames,
                    blocks=blocks,
                    tokens_per_frame=frame_tokens,
                    reference_tokens=frame_tokens,
                    history_ver=new_ver,
                    _pool_owned=False,
                    _pool_tokens=0,
                )
        return out

    def _capture_graph(self, sig, x, ref, t_tensor, audio, rope, *, commit):
        if self._graph_stream is None:
            self._graph_stream = torch.cuda.Stream(device=self.device)
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        sx = x.detach().clone()
        sref = ref.detach().clone()
        saudio = audio.detach().clone()
        st = t_tensor.detach().clone()
        prev = torch.cuda.current_stream(self.device)
        self._graph_stream.wait_stream(prev)
        with torch.cuda.stream(self._graph_stream):
            for _ in range(2):
                _ = self._core_forward(sx, sref, st, saudio, False, rope, commit)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                pool=self._graph_pool,
                stream=self._graph_stream,
                capture_error_mode="thread_local",
            ):
                sout = self._core_forward(sx, sref, st, saudio, False, rope, commit)
        prev.wait_stream(self._graph_stream)
        torch.cuda.synchronize(self.device)
        entry = {"graph": graph, "x": sx, "ref": sref, "audio": saudio, "t": st, "out": sout}
        if len(self._graphs) >= 8:
            self._graphs.clear()
        self._graphs[sig] = entry
        return entry

    @torch.inference_mode()
    def sample_chunk(
        self,
        ref: torch.Tensor,
        cache: dict,
        context: torch.Tensor,
        audio: torch.Tensor | None,
        latents: int,
        generator: torch.Generator,
        cancel_check=None,
    ) -> torch.Tensor | None:
        x = torch.randn(
            (1, 48, latents, *ref.shape[-2:]), generator=generator, device=self.device, dtype=torch.bfloat16
        )
        for step, t in enumerate(TIMESTEPS):
            if cancel_check is not None and cancel_check():
                return None
            flow = self.predict(x, ref, context, audio, cache, [t])
            clean = x.float() - (t / 1000.0) * flow.float()
            if step + 1 < len(TIMESTEPS):
                sigma = TIMESTEPS[step + 1] / 1000.0
                noise = torch.randn(x.shape, generator=generator, device=self.device, dtype=torch.float32)
                x = ((1.0 - sigma) * clean + sigma * noise).to(torch.bfloat16)
            else:
                x = clean.to(torch.bfloat16)
        return x


def new_kv_cache(
    keep_first_blocks: int = 1, recent_blocks: int = 2, *, in_pool: bool = True, cpu_offload: bool = False
) -> dict:
    return {
        "video_frames": 0,
        "blocks": [],
        "layers": [],
        "keep_first_blocks": keep_first_blocks,
        "recent_blocks": recent_blocks,
        "in_pool": in_pool,
        "cpu_offload": cpu_offload,
        "_pool_owned": False,
        "_pool_tokens": 0,
    }
