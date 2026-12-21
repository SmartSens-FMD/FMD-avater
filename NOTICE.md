# Third-party notices

| Component | Included material | Attribution |
|---|---|---|
| Wan2.2 | [Wan modules](fmd_avatar/vendor/wan/) for text encoding, reference encoding and decoding | [Wan2.2](https://github.com/Wan-Video/Wan2.2) · [Apache License 2.0](fmd_avatar/vendor/LICENSE) |
| Optional LightVAE wrapper | [Bundled decoder wrapper](fmd_avatar/vendor/lightvae_5b_wrapper.py) | Adapted from [LongLive 2.0](https://github.com/NVlabs/LongLive/blob/1bf21ffe284388960c633c013081d26bb68cc78e/LongLive2.0/utils/lightvae_5b_wrapper.py) under the [Apache License 2.0](fmd_avatar/vendor/LICENSE). Changes include local imports, safetensors support and decoder-only loading. |
| TAEHV | [Decoder implementation](fmd_avatar/vendor/taehv/taehv.py) | Ollin Boer Bohan, [MIT license](fmd_avatar/vendor/taehv/LICENSE), [upstream revision](fmd_avatar/vendor/taehv/UPSTREAM.json) |
| DiffSynth-Studio | Adapted motion encoder and rotary position logic in [support.py](fmd_avatar/models/support.py) | [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) |

PyTorch, Triton, Transformers, FlashAttention, SageAttention and PyAV are installed separately. Their respective terms apply.

Model weights are distributed separately. No rights to reuse the likenesses shown in the documentation are granted here. The bundled third-party licenses apply to their corresponding components. A license for the project’s original code has yet to be selected.
