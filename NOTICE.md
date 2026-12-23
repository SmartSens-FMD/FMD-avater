# Third-party notices

| Component | Included material | Attribution |
|---|---|---|
| Wan2.2 | [Wan modules](ss_avatar/vendor/wan/) for text encoding, reference encoding and decoding | [Wan2.2](https://github.com/Wan-Video/Wan2.2) · [Apache License 2.0](ss_avatar/vendor/LICENSE) |
| Optional LightVAE wrapper | [Bundled decoder wrapper](ss_avatar/vendor/lightvae_5b_wrapper.py) | Adapted from [LongLive 2.0](https://github.com/NVlabs/LongLive/blob/1bf21ffe284388960c633c013081d26bb68cc78e/LongLive2.0/utils/lightvae_5b_wrapper.py) under the [Apache License 2.0](ss_avatar/vendor/LICENSE). Changes include local imports, safetensors support and decoder-only loading. |
| TAEHV | [Decoder implementation](ss_avatar/vendor/taehv/taehv.py) | Ollin Boer Bohan, [MIT license](ss_avatar/vendor/taehv/LICENSE), [upstream revision](ss_avatar/vendor/taehv/UPSTREAM.json) |
| DiffSynth-Studio | Adapted motion encoder and rotary position logic in [support.py](ss_avatar/models/support.py) | [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) |

PyTorch, Triton, Transformers, FlashAttention, SageAttention and PyAV are installed separately. Their respective terms apply.

## SS-Avatar licensing

The original SS-Avatar code, model weights and documentation are licensed under [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](LICENSE) ([license summary](https://creativecommons.org/licenses/by-nc-sa/4.0/)). Credit the [SS-Avatar contributors](https://github.com/SmartSens-FMD/SS-Avatar), link to the license and indicate any changes. Share adaptations under the same or a compatible license for noncommercial use.

Model weights are distributed separately. Upstream models and third-party materials remain subject to their respective terms. No rights to reuse the likenesses shown in the documentation are granted here.
