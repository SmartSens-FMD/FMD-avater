<p align="center">
  <img src="assets/banner.svg" alt="SS-Avatar · Audio-Driven, Text-Controllable Real-Time Avatars on a Single Consumer GPU" width="100%">
</p>

<p align="center"><strong>English</strong> &nbsp;|&nbsp; <a href="README_zh-CN.md">简体中文</a></p>
<p align="center">
  <a href="#demos"><img src="assets/nav-demos.svg" width="16" height="16" alt="" align="absmiddle">&nbsp;<strong>Demos</strong></a> &nbsp;·&nbsp;
  <a href="#model"><img src="assets/nav-model.svg" width="16" height="16" alt="" align="absmiddle">&nbsp;<strong>Model</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start"><img src="assets/nav-quick-start.svg" width="16" height="16" alt="" align="absmiddle">&nbsp;<strong>Quick Start</strong></a>
</p>

**SS-Avatar** generates **audio-driven, text-controllable avatars in real time on a single consumer GPU** such as the GeForce RTX 5090. Built on Wan2.2 5B, it uses a photo or short clip to set the character. Speech drives lip sync, while text prompts guide expressions and gestures.

<!-- SLOT:links | Project page, model weights, technical report -->

## Latest News

<!-- SLOT:news | Add new entries at the top, newest first.
- **[YYYY-MM-DD]** Update summary. [Details](URL)
-->

- **Coming soon** — We’re releasing a **real-time Q&A system** built on SS-Avatar. You’ll be able to ask questions by voice and hear the avatar respond with synchronized lip movements and expressions.
- **On the roadmap** — We plan to release a version of SS-Avatar that supports **real-time 720p inference on a single NVIDIA GeForce RTX 5090 GPU**.
- **[2026-12-21]** **SS-Avatar v0.1** is here! This release includes **two built-in character LoRAs**, provisionally named `***` and `###`. SS-Avatar generates **640 × 960** portrait video in real time on **a single consumer GPU**, the NVIDIA GeForce RTX 5090. Speech drives lip sync, while text prompts guide expressions and gestures. You can [save an MP4 locally](#2-local-inference) or [stream video over WebSocket](#3-streaming-inference) as audio arrives.

## Architecture

<p align="center">
  <img src="assets/architecture.svg" width="100%" alt="A reference, motion prompt and speech condition the Wan2.2 5B DiT. A KV cache carries visual history. The decoder output and original speech form a video stream.">
</p>

The [DiT](ss_avatar/models/dit.py) generates video in blocks and uses a sliding KV cache to carry visual context across blocks. The [streaming engine](ss_avatar/engine.py) decodes completed blocks with our fine-tuned **TAEHV** decoder while the next block is being generated. It then combines the frames with the original speech.

## Demos

<table>
<thead>
<tr>
<th width="33%" align="center">Long-Form Speech<br><sub>5 min · Consistent identity</sub></th>
<th width="33%" align="center">Motion Transitions<br><sub>1 min 23 sec · Text control</sub></th>
<th width="33%" align="center">Real-Time Q&amp;A<br><sub>Coming soon · Motion preview</sub></th>
</tr>
</thead>
<tbody>
<tr>
<td width="33%" align="center" valign="middle">

https://github.com/user-attachments/assets/0173990c-11b1-4183-a98f-c155be2aa382

</td>
<td width="33%" align="center" valign="middle">

https://github.com/user-attachments/assets/0f7ec297-f13c-4229-ad14-02341cec7b23

</td>
<td width="33%" align="center" valign="middle">

https://github.com/user-attachments/assets/f388140f-8919-4c1b-a0d6-275fc623aafc

</td>
</tr>
</tbody>
</table>

## Model

Place the model files under `checkpoints/` in the repository root.

<!-- SLOT:weights -->
| Model | Path relative to `checkpoints/` | Download |
|---|---|---|
| **SS-Avatar DiT · FP8** | `avatar-fp8.safetensors` | **Coming Soon** |
| **TAEHV** · fine-tuned Wan2.2 Super decoder | `tae.pth` | **Coming Soon** |
| **Wan2.2-TI2V-5B** · VAE + UMT5 | `Wan2.2-TI2V-5B/` | [Hugging Face](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) |
| **Wav2Vec2** · XLSR-53 English | `wav2vec2-large-xlsr-53-english/` | [Hugging Face](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-english) |
<!-- END:weights -->

Use a checkpoint trained with six latent frames per block. Rebuild video reference caches after upgrading. See [model compatibility and checksum](docs/models.md).

Keep the tokenizer and processor files in their respective model directories. No separate download is needed. To use a different root, set `AVATAR_MODELS`. See the [full file layout](docs/models.md).

Talking is the base mode. In the released weights, gestures such as waving come from character-specific LoRA fine-tuning and may not transfer reliably to other avatars.

## Quick Start

### 1. Installation

Use Linux, Python 3.12 and an NVIDIA GPU with row-wise FP8 support. Building FlashAttention requires a CUDA toolkit and compiler compatible with PyTorch 2.8.0 + CUDA 12.8.

```bash
git clone https://github.com/SmartSens-FMD/SS-Avatar.git
cd SS-Avatar
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel packaging ninja psutil
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

### 2. Local Inference

Prepare the [model files](#model) and supply your own inputs. The output matches the reference dimensions. Example sizes include **640 × 960**, **576 × 1024**, or **480 × 832** for portrait and **960 × 640** for landscape (width × height).

- `inputs/portrait.png` — a reference image with room for the speaker to wave
- `inputs/speech.wav` — mono PCM16 WAV at 16, 24 or 48 kHz

```bash
source configs/rtx5090.sh
export A2V_DECODER=tae
python -m ss_avatar.infer \
  --reference inputs/portrait.png \
  --audio inputs/speech.wav \
  --prompt "The speaker waves hello with one hand while talking to the camera. Static camera." \
  --seed 42 --output outputs/speech.mp4
```

To vary gestures across blocks, replace `--prompt "..."` with `--motion presenter_weighted`. Choose a new output filename for each run.

### 3. Streaming Inference

**Terminal 1 · Start the server**

```bash
source .venv/bin/activate
source configs/rtx5090.sh
export A2V_DECODER=tae
python -m ss_avatar.server --reference inputs/portrait.png
```

**Terminal 2 · Send audio from the repository root**

```bash
source .venv/bin/activate
python -m examples.stream \
  --audio inputs/speech.wav --pace \
  --prompt "The speaker waves hello with one hand. Static camera." \
  --output outputs/stream.mp4
```

The [WebSocket client](docs/streaming.md) sends 100 ms audio packets at playback speed with `--pace` and saves incoming video fragments to `outputs/stream.mp4`.

## Performance

<details>
<summary>Current inference settings</summary>

| Setting | Current value |
|---|---|
| Denoising | 4 steps per block, followed by a clean KV cache update |
| Visual history | 1 fixed block + 2 recent blocks, with the reference frame stored separately |
| Block size | Each block, including the first, contains 6 latent frames, corresponding to 24 video frames (1 second at 24 fps). |
| Decoding | Up to 8 frames per slice at a playback rate of 24 fps |

</details>

<!-- SLOT:benchmarks | Add benchmark settings and measured results -->

### First-frame A2V benchmarks

| GPU | Resolution (W × H) | Avg. time to first frame | Peak VRAM | Avg. FPS |
|---|---|---:|---:|---:|
| RTX 5090 | 640 × 960 | 698 ms | 19.83 GiB | 25.45 |
| RTX 5090 | 576 × 1024 | 674 ms | 19.11 GiB | 28.96 |
| RTX PRO 6000D | 480 × 832 | 613.6 ms | 16.20 GiB | 31.43 |

[Acceleration guide](docs/acceleration.md)

## Community

> Community links coming soon.

<!-- SLOT:community | Add community links or a group QR code here -->

## Acknowledgements

We thank the teams behind [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Self Gradient Forcing (SGF)](https://github.com/zhuang2002/Self_Gradient_Forcing), [LightVAE](https://github.com/ModelTC/LightVAE), [wav2vec 2.0](https://arxiv.org/abs/2006.11477) and [TAEHV](https://github.com/madebyollin/taehv) for their research and open-source contributions.

## License

The original SS-Avatar code, model weights and documentation are licensed under [CC BY-NC-SA 4.0](LICENSE). You may share and adapt them for **noncommercial purposes**. When sharing, credit the authors, link to the license and indicate any changes. Share adaptations under the same or a compatible license.

Third-party components retain their own licenses. See [third-party notices](NOTICE.md).
