"""In-process media pipeline: LightVAE/TAE decoders, on-demand Wan VAE encoder."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fmd_avatar.paths import MODELS_ROOT

DEFAULT_TAE_CHECKPOINT = Path(
    os.environ.get(
        "A2V_TAE_CHECKPOINT",
        str(MODELS_ROOT / "tae.pth"),
    )
)


class RGBDecoder:
    @torch.inference_mode()
    def decode_rgb(
        self,
        latent: torch.Tensor,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Decode normalized [1, 48, T, H, W] latent chunk into uint8 RGB [T_out, height, width, 3] via persistent pinned DMA."""
        rgb = self.decode(latent)
        x = rgb[0, :, :, :height, :width].clamp(0.0, 1.0)
        gpu_u8 = (x * 255.0).round().byte().permute(1, 2, 3, 0).contiguous()
        if self._pinned_buf is None or self._pinned_buf.shape != gpu_u8.shape:
            self._pinned_buf = torch.empty(gpu_u8.shape, dtype=torch.uint8, pin_memory=True)
        self._pinned_buf.copy_(gpu_u8, non_blocking=True)
        torch.cuda.current_stream(latent.device).synchronize()
        return self._pinned_buf.numpy().copy()


class TAEDecoder(RGBDecoder):
    """Resident in-process TAEW2.2 Super streaming decoder (~0.1 GiB VRAM)."""

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_TAE_CHECKPOINT,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.float32,
    ):
        from fmd_avatar.vendor.streaming_tae import StatefulTAEDecoder, load_tae

        self.checkpoint = Path(checkpoint).resolve()
        self.device = torch.device(device)
        self.dtype = dtype
        self.stream = StatefulTAEDecoder(
            load_tae(self.checkpoint, str(self.device), dtype), channels_last=True
        )
        self._pinned_buf: torch.Tensor | None = None

    def reset(self):
        self.stream.reset()

    def decode(self, latent):
        return self.stream.decode(latent)


def lightvae_checkpoint():
    return Path(os.getenv("A2V_LIGHTVAE_CHECKPOINT", MODELS_ROOT / "lightvae/decoder.safetensors"))


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _lightvae_rms_norm_cl_kernel(
        X,
        GAMMA,
        OUT,
        rows,
        scale,
        eps,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SILU: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
        col = tl.arange(0, BLOCK_C)
        mask = (row[:, None] < rows) & (col[None, :] < C)
        offs = row[:, None] * C + col[None, :]
        dtype = X.dtype.element_ty
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        inv_norm = 1.0 / tl.maximum(tl.sqrt(tl.sum(x * x, axis=1)), eps)
        gamma = tl.load(GAMMA + col, mask=col < C, other=0.0).to(tl.float32) * scale
        v = x * inv_norm[:, None] * gamma[None, :]
        if SILU:
            v = v / (1.0 + tl.exp(-v))
        tl.store(OUT + offs, v.to(dtype), mask=mask)

    _HAS_LIGHTVAE_TRITON = True
except ImportError:
    _HAS_LIGHTVAE_TRITON = False


def _triton_rms_norm_cl(
    x: torch.Tensor, gamma: torch.Tensor, scale: float, silu: bool = False
) -> torch.Tensor:
    c = x.shape[1]
    if x.dim() == 5:
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
            x = x.contiguous(memory_format=torch.channels_last_3d)
        x_rows = x.permute(0, 2, 3, 4, 1).reshape(-1, c)
    else:
        if not x.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        x_rows = x.permute(0, 2, 3, 1).reshape(-1, c)
    out = torch.empty_like(x)
    out_rows = (
        out.permute(0, 2, 3, 4, 1).reshape(-1, c) if x.dim() == 5 else out.permute(0, 2, 3, 1).reshape(-1, c)
    )
    rows = x_rows.shape[0]
    block_c = triton.next_power_of_2(c)
    block_p = max(1, 4096 // block_c)
    _lightvae_rms_norm_cl_kernel[(triton.cdiv(rows, block_p),)](
        x_rows,
        gamma,
        out_rows,
        rows,
        float(scale),
        1e-12,
        C=c,
        BLOCK_C=block_c,
        SILU=silu,
        BLOCK_P=block_p,
        num_warps=4,
    )
    return out


def _install_lightvae_fastpath(model) -> None:
    """Eliminate spatial F.pad copies and fuse channels-last RMSNorm+SiLU on CUDA."""
    import types

    from torch import nn

    from fmd_avatar.vendor.wan.vae2_2 import CACHE_T, CausalConv3d, ResidualBlock, RMS_norm, unpatchify

    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last_3d)
        elif isinstance(m, nn.Conv2d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
        elif isinstance(m, RMS_norm):
            m._flat_gamma = m.gamma.detach().reshape(-1).contiguous()

    def fast_causal_conv(self, x, cache_x=None):
        pw, _, ph, _, pt_left, _ = self._padding
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
            x = x.contiguous(memory_format=torch.channels_last_3d)
        if cache_x is not None and pt_left > 0:
            t_cat = cache_x.shape[2] + x.shape[2]
            cat_buf = torch.empty(
                (x.shape[0], x.shape[1], t_cat, x.shape[3], x.shape[4]),
                dtype=x.dtype,
                device=x.device,
                memory_format=torch.channels_last_3d,
            )
            cat_buf[:, :, : cache_x.shape[2]].copy_(cache_x)
            cat_buf[:, :, cache_x.shape[2] :].copy_(x)
            x = cat_buf
            pt_left -= cache_x.shape[2]
        if pt_left > 0:
            pad_buf = torch.empty(
                (x.shape[0], x.shape[1], pt_left + x.shape[2], x.shape[3], x.shape[4]),
                dtype=x.dtype,
                device=x.device,
                memory_format=torch.channels_last_3d,
            )
            pad_buf[:, :, :pt_left].zero_()
            pad_buf[:, :, pt_left:].copy_(x)
            x = pad_buf
        return F.conv3d(x, self.weight, self.bias, self.stride, (0, ph, pw), self.dilation, self.groups)

    def fast_resblock(self, x, feat_cache=None, feat_idx=None):
        if feat_idx is None:
            feat_idx = [0]
        h = self.shortcut(x)
        norm1, _, conv1, norm2, _, _, conv2 = self.residual
        x = _triton_rms_norm_cl(x, norm1._flat_gamma, norm1.scale, silu=True)
        for conv, post_norm in ((conv1, norm2), (conv2, None)):
            if feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat([feat_cache[idx][:, :, -1:].to(cache_x.device), cache_x], dim=2)
                x = conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = conv(x)
            if post_norm is not None:
                x = _triton_rms_norm_cl(x, post_norm._flat_gamma, post_norm.scale, silu=True)
        return x.add_(h) if h is not x else x

    for m in model.modules():
        if isinstance(m, CausalConv3d):
            m.forward = types.MethodType(fast_causal_conv, m)
        elif isinstance(m, ResidualBlock):
            m.forward = types.MethodType(fast_resblock, m)
        elif isinstance(m, RMS_norm) and m.channel_first and isinstance(m.bias, float) and m.bias == 0.0:
            m.forward = types.MethodType(
                lambda self, x: _triton_rms_norm_cl(x, self._flat_gamma, self.scale, silu=False), m
            )

    if isinstance(model.decoder.head[0], RMS_norm) and isinstance(model.decoder.head[1], nn.SiLU):
        head_norm = model.decoder.head[0]
        head_norm.forward = types.MethodType(
            lambda self, x: _triton_rms_norm_cl(x, self._flat_gamma, self.scale, silu=True), head_norm
        )
        model.decoder.head[1] = nn.Identity()

    def fast_cached_decode(self, z, scale):
        z = (z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)).contiguous(
            memory_format=torch.channels_last_3d
        )
        x = self.conv2(z)
        pieces = []
        offset = 0
        if self._feat_map[0] is None:
            self._conv_idx = [0]
            pieces.append(
                self.decoder(
                    x[:, :, :1], feat_cache=self._feat_map, feat_idx=self._conv_idx, first_chunk=True
                )
            )
            offset = 1
        if offset < x.shape[2]:
            self._conv_idx = [0]
            pieces.append(self.decoder(x[:, :, offset:], feat_cache=self._feat_map, feat_idx=self._conv_idx))
        out = torch.cat(pieces, dim=2) if len(pieces) > 1 else pieces[0]
        return unpatchify(out, patch_size=2)

    model.cached_decode = types.MethodType(fast_cached_decode, model)


class LightVAEDecoder(RGBDecoder):
    """Vidu-S3 EMA decoder with causal state shared across micro-fragments."""

    def __init__(self, device):
        from safetensors.torch import load_file

        from fmd_avatar.vendor.lightvae_5b_wrapper import LightVAE5BWrapper, _map_lightvae_key_to_wanvae

        self.checkpoint = lightvae_checkpoint()
        self.dtype = torch.bfloat16
        self.vae = LightVAE5BWrapper(
            str(self.checkpoint), pruning_rate=0.75, dtype=self.dtype, device=device
        ).eval()
        weights = load_file(str(self.checkpoint), device="cpu")
        ema = {}
        for key in weights:
            if key.startswith("ae.student."):
                name = _map_lightvae_key_to_wanvae(key.removeprefix("ae.student."))
                if name is not None:
                    ema[name] = weights["model_ema." + key.replace(".", "")]
        if not ema:
            raise ValueError("No EMA decoder weights found")
        self.vae.model.load_state_dict(ema, strict=True)
        if (
            _HAS_LIGHTVAE_TRITON
            and torch.device(device).type == "cuda"
            and os.getenv("A2V_LIGHTVAE_FASTPATH", "1") != "0"
        ):
            _install_lightvae_fastpath(self.vae.model)
        self._pinned_buf = None

    def reset(self):
        self.vae.model.clear_cache()

    def decode(self, latent):
        pixels = self.vae.decode_to_pixel(latent.transpose(1, 2), use_cache=True)
        return pixels.transpose(1, 2).add_(1).mul_(0.5)


@torch.inference_mode()
def encode_wan_latents(pixels_nchw_norm: torch.Tensor, device: str | torch.device = "cuda:0") -> torch.Tensor:
    """On-demand Encoder-Only Wan2.2 5B VAE: loads, encodes [1,3,T,H,W] in [-1,1], then frees VRAM."""
    from fmd_avatar.vendor.wan_5b_wrapper import WanVAEWrapper

    dev = torch.device(device)
    vae = WanVAEWrapper()
    try:
        # clear_cache walks both submodules. Prune on CPU before moving the encoder.
        vae.model.decoder = torch.nn.Identity()
        vae.model.conv2 = torch.nn.Identity()
        vae = vae.to(device=dev, dtype=torch.float32).eval()
        with torch.autocast(device_type=dev.type, enabled=False):
            latents = vae.encode_to_latent(pixels_nchw_norm.to(device=dev, dtype=torch.float32)).cpu()
    finally:
        del vae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return latents
