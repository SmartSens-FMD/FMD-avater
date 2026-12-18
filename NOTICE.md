# Third-party notices

| Component | Included material | Attribution |
|---|---|---|
| Wan and LongLive | [Wan modules and integration wrappers](fmd_avatar/vendor/) for text encoding, reference encoding and decoding | [Wan2.2](https://github.com/Wan-Video/Wan2.2) and [LongLive](https://github.com/NVlabs/LongLive). The [bundled license](fmd_avatar/vendor/LICENSE) accompanies the vendor tree. Imports and wrappers were adapted for this package. |
| TAEHV | [Decoder implementation](fmd_avatar/vendor/taehv/taehv.py) | Ollin Boer Bohan, [MIT license](fmd_avatar/vendor/taehv/LICENSE), [upstream revision](fmd_avatar/vendor/taehv/UPSTREAM.json) |
| DiffSynth-Studio | Adapted motion encoder and rotary position logic in [support.py](fmd_avatar/models/support.py) | [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) |

LightVAE integration expects compatible Vidu-S3 decoder tensors. PyTorch, Triton, Transformers, FlashAttention, SageAttention and PyAV are installed separately. Their respective terms apply.

No model weights, likenesses, recordings or rights to reproduce them are supplied here. The bundled third-party licenses apply to their corresponding components. A license for the project’s original code has yet to be selected.
