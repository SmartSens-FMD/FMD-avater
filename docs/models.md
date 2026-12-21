# Model files · 模型文件

The current DiT uses one merged FP8 checkpoint, `avatar-fp8.safetensors`. Obtain it and the supporting components separately. The default directory is `checkpoints/` under the working directory. Set `AVATAR_MODELS` before starting Python to change it.

当前版本使用一个已融合的 FP8 主模型文件。请另行准备下列编码器和一种解码器。默认从当前工作目录的 `checkpoints/` 读取，也可以在启动前设置 `AVATAR_MODELS`。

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
├── lightvae/decoder.safetensors
└── tae.pth
```

## DiT checkpoint · 主模型

Both the CLI and the streaming server load the same file. The [DiT loader](../fmd_avatar/models/dit.py) reads the quantized projections listed in the `fmd_avatar_fp8` metadata, their per-row scales and the remaining tensors. To override only the DiT path, set `AVATAR_A2V_CHECKPOINT` to the merged file.

本地推理和流式服务共用同一个主模型，启动时直接读取量化权重与缩放因子。若主模型单独存放，可用以下环境变量指定文件路径。

```bash
export AVATAR_A2V_CHECKPOINT="/path/to/avatar-fp8.safetensors"
```

## Shared components · 公共组件

- [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) supplies the VAE encoder, UMT5-XXL weights and tokenizer. Cached references skip the VAE encoder.
- The Wav2Vec2 encoder expects a compatible XLSR-53 English CTC state dictionary with a 33-entry vocabulary and the matching local processor files.
- Choose **one** decoder. The RTX 5090 preset uses the LightVAE decoder we fine-tuned for FMD-Avatar. Its checkpoint follows the Vidu-S3 layout with student and EMA tensors. The optional TAE path expects a Wan2.2 Super TAE checkpoint. See [configuration](acceleration.md) for file overrides.

RTX 5090 预设使用团队为 FMD-Avatar 微调的 LightVAE 解码器。分词器和处理器随对应模型一起准备，无需单独下载。使用参考缓存时可以跳过 Wan VAE 编码。请仅使用来源可信且获授权的模型文件。

## Cache a reference · 预处理参考素材

```bash
python -m fmd_avatar.reference inputs/portrait.png outputs/reference.safetensors
python -m fmd_avatar.infer --reference outputs/reference.safetensors \
  --audio inputs/speech.wav --output outputs/cached.mp4
```

Images keep their original dimensions. The encoder pads to multiples of 32 and the decoder crops the output. Use even dimensions for H.264. A constant 24 fps clip supplies its first 89 frames, corresponding to a reference and 6 + 8 + 8 latent positions. The clip's audio is ignored. Choose a quiet reference clip with a stationary camera. The cache stores visual latents, so treat it as private media.

图片和视频都可以预处理为缓存。视频入口读取 24 fps 素材的前 89 帧，不使用原音轨。建议使用固定机位、人物自然静立的短片。缓存包含人物视觉信息，应与原素材同等保护。
