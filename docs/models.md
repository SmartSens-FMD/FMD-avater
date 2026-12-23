# Model files · 模型文件

The SS-Avatar DiT uses one merged FP8 checkpoint, `avatar-fp8.safetensors`. Obtain it and the supporting components separately. The default directory is `checkpoints/` under the working directory. Set `AVATAR_MODELS` before starting Python to change it.

SS-Avatar 使用一个已融合的 FP8 主模型文件。请另行准备下列编码器和一种解码器。默认从当前工作目录的 `checkpoints/` 读取，也可以在启动前设置 `AVATAR_MODELS`。

```text
checkpoints/
├── avatar-fp8.safetensors
├── Wan2.2-TI2V-5B/
│   ├── Wan2.2_VAE.pth
│   ├── models_t5_umt5-xxl-enc-bf16.pth
│   └── google/umt5-xxl/
├── wav2vec2-large-xlsr-53-english/
│   ├── model.safetensors
│   └── … processor and tokenizer files
└── tae.pth
```

## DiT checkpoint · 主模型

Use the merged SS-Avatar FP8 checkpoint with its original metadata intact. The loader checks the six-latent block size, 1+2 history and reset RoPE. Earlier checkpoints trained with eight-latent continuation blocks are incompatible. Rebuild video reference caches from the original clip after upgrading. Single-image caches remain compatible.

请使用已合并的 SS-Avatar FP8 主模型，并保留原始元数据。当前推理代码要求每块固定为 6 个 latent，不兼容后续块为 8 个 latent 的旧版权重。升级后请用原视频重新生成参考缓存，单图缓存可继续使用。

```bash
echo "45cad2e34eaa031197ed2860be024c5ddaa589a5a7904f90d752001806d24578  checkpoints/avatar-fp8.safetensors" | sha256sum -c -
```

Both the CLI and the streaming server load the same file. The [DiT loader](../ss_avatar/models/dit.py) reads the quantized projections, per-row scales and remaining tensors directly from this checkpoint. To override only the DiT path, set `AVATAR_A2V_CHECKPOINT` to the merged file.

本地推理和流式服务共用同一个主模型，启动时直接读取量化权重与缩放因子。若主模型单独存放，可用以下环境变量指定文件路径。

```bash
export AVATAR_A2V_CHECKPOINT="/path/to/avatar-fp8.safetensors"
```

## Shared components · 公共组件

- [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) supplies the VAE encoder, UMT5-XXL weights and tokenizer. Cached references skip the VAE encoder.
- The Wav2Vec2 encoder expects a compatible XLSR-53 English CTC state dictionary with a 33-entry vocabulary and the matching local processor files.
- The examples use our fine-tuned [TAEHV](https://github.com/madebyollin/taehv) decoder for Wan2.2 Super (`taew2_2_super`). Place the checkpoint at `checkpoints/tae.pth` or set `A2V_TAE_CHECKPOINT`. Set `A2V_DECODER=tae` **after** sourcing a GPU preset.

示例使用团队基于 TAEHV 的 Wan2.2 Super 版本微调的解码器。将权重放入 `checkpoints/tae.pth`，或通过 `A2V_TAE_CHECKPOINT` 指定文件路径。加载显卡预设后，再设置 `A2V_DECODER=tae`。

分词器和处理器随对应模型一起准备，无需单独下载。使用参考缓存时可以跳过 Wan VAE 编码。请仅使用来源可信且获授权的模型文件。

## Cache a reference · 预处理参考素材

```bash
python -m ss_avatar.reference inputs/portrait.png outputs/reference.safetensors
python -m ss_avatar.infer --reference outputs/reference.safetensors \
  --audio inputs/speech.wav --output outputs/cached.mp4
```

Images keep their original dimensions. The encoder pads to multiples of 32 and the decoder crops the output. Use even dimensions for H.264. A constant 24 fps clip supplies its first 73 frames, corresponding to a reference and 6 + 6 + 6 latent positions. The clip's audio is ignored. Choose a quiet reference clip with a stationary camera. The cache stores visual latents, so treat it as private media.

图片和视频都可以预处理为缓存。视频入口读取 24 fps 素材的前 73 帧，不使用原音轨。建议使用固定机位、人物自然静立的短片。缓存包含人物视觉信息，应与原素材同等保护。
