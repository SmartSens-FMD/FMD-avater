# Inference acceleration · 推理加速

Set environment variables before importing the engine. The presets configure backends only. They do not install CUDA extensions or select a weight file.

启动前选择配置。两套配置共用同一个已融合的 FP8 主模型。请按目标显卡、驱动、CUDA 与 PyTorch 版本安装相匹配的扩展。

| Variable | Default | Options and effect |
|---|---|---|
| `AVATAR_A2V_CHECKPOINT` | `$AVATAR_MODELS/avatar-fp8.safetensors` | Path to the [merged FP8 checkpoint](models.md) |
| `A2V_ATTENTION` | `fa2` | `fa2`, `fa3`, `sage`, `auto` |
| `A2V_SAGE_FLASH_BACKEND` | `fa2` | `fa2` or `fa3` for cross-attention and short sequences in Sage mode |
| `A2V_DECODER` | `auto` | `lightvae` or `tae`. Auto prefers LightVAE when its file exists |
| `A2V_CUDA_GRAPH` | `1` | Capture steady denoising and clean KV updates separately |
| `A2V_OFFLOAD_T5` | `1` | Move UMT5 back to CPU after prompt encoding |
| `A2V_TRITON_ROPE` | `1` | Fuse Q/K RMSNorm and rotary embeddings. Set to 0 for PyTorch rotation |
| `A2V_LIGHTVAE_FASTPATH` | `1` | Channels-last 3D convolutions and fused RMSNorm/SiLU |
| `A2V_TAE_BF16` | `0` | Use BF16 instead of FP32 for the TAE decoder |
| `A2V_AUDIO_LEFT_FRAMES` | `36` | Wav2Vec2 left context in video frames at 24 fps |

Both GPU presets select LightVAE. The README examples override that choice with `A2V_DECODER=tae` for the fine-tuned TAEHV decoder. The two backends require different weights. Use `A2V_TAE_CHECKPOINT` (default `$AVATAR_MODELS/tae.pth`) or `A2V_LIGHTVAE_CHECKPOINT` (default `$AVATAR_MODELS/lightvae/decoder.safetensors`) to override the corresponding path. Use `CUDA_VISIBLE_DEVICES` to select the physical GPU before launch.

## Attention

- **FA2** requires `flash_attn`. The [RTX 5090 preset](../configs/rtx5090.sh) targets SM120 with FA2 and LightVAE. This is an unvalidated configuration.
- **FA3** requires a compatible Hopper build exposing `flash_attn_interface`. Install it or include the module directory on `PYTHONPATH`.
- **Sage** calls `sageattention.sageattn` for self-attention when both lengths are at least 16. The [H200 preset](../configs/h200.sh) targets SageAttention 2.2.0 with FA3 for the other attention calls. The SageAttention2++ SM90 kernel uses INT8 Q/K and FP8 PV. The specific kernel depends on the installed extension.
- **Auto** prefers a discoverable FA3 on SM90, then Sage, then FA2. A detected module can still be incompatible with the GPU or PyTorch build.

```bash
source configs/h200.sh
# Alternatively, use source configs/rtx5090.sh on the target device.
export A2V_DECODER=tae
```

## W8A8 inference · 量化推理

The merged checkpoint stores FP8 E4M3FN weights and one FP32 scale per output row. At inference time, the [Triton kernels](../fmd_avatar/acceleration/kernels.py) dynamically quantize each activation row. [FP8Linear](../fmd_avatar/acceleration/fp8.py) passes both scales to `torch._scaled_mm`.

The 30 Transformer blocks contribute 300 projections. Eleven audio injectors contribute 44 more. The matrix multiply returns BF16, and the visual KV cache stays in BF16. Audio encoding and time conditioning use FP32. Triton kernels fuse normalization, modulation, activation quantization, gated residuals and cache rotation.

主模型文件已包含逐行量化的 FP8 权重及其缩放因子。推理时对每行激活动态量化，矩阵乘法输出和视觉 KV 缓存均使用 BF16。注意力后端可以单独选择。

## Streaming memory

Each block runs four read-only denoising passes at 1000, 937.5, 833.3333 and 625, followed by one clean KV update at zero. Once the cache holds the reference, six fixed latents and two recent eight-latent blocks, each new commit drops the older recent block and rotates the time component of the retained keys. CUDA Graphs are captured on demand at this steady shape. Separate CUDA streams overlap generation and decoding. A CPU worker encodes H.264 and AAC.

视频历史长度固定，音频上下文独立维护。默认向左保留 1.5 秒音频，向右最多读取已经到达的 0.5 秒音频。T5 对未缓存的提示词需重新编码，启用卸载时仍可能产生瞬时显存峰值。
