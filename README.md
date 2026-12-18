<p align="center"><img src="assets/banner.svg" alt="FMD-Avatar · Streaming audio-driven video generation" width="100%"></p>

<p align="center"><strong>English</strong> · <a href="README_zh-CN.md">简体中文</a></p>
<p align="center"><a href="#demos">Demos</a> · <a href="#architecture">Architecture</a> · <a href="#model">Model</a> · <a href="#quick-start">Quick start</a> · <a href="#performance">Performance</a> · <a href="docs/streaming.md">Streaming API</a></p>

<!-- SLOT:links | Add verified project, model card and technical report links here. -->

**FMD-Avatar** turns speech and a reference image or clip into a talking avatar. The supplied voice drives the mouth movements and stays on the soundtrack. A text prompt guides expressions and gestures. Save an MP4 locally or stream video while audio is still arriving.

| Denoising | Linear layers | Playback | Fragment |
|---|---|---|---|
| 4 steps | FP8 W8A8 | 24 fps | ≤ 8 frames |

> **Preview** · Public downloads and demo videos are pending. The standalone inference entry points and GPU presets still need hardware validation.

<!-- SLOT:news | On release, replace the preview note with dated updates and release links. -->

## Demos

### Speech in motion

The planned demo pairs an incoming speech waveform with the generated video. Turn on sound to compare lip movements with pauses and changes in pace.

<!-- SLOT:stream -->
<p align="center"><img src="assets/demo-stream.svg" alt="Streaming speech demo · video coming soon" width="100%"></p>
<!-- END:stream -->

### Same voice, different gestures

Use the same reference, audio and seed for both clips. Change only the motion prompt to see how the speaker's body language responds.

<table>
<tr>
<td width="50%" valign="top">
<!-- SLOT:subtle -->
<img src="assets/demo-subtle.svg" width="100%" alt="Subtle motion · video coming soon">
<!-- END:subtle -->
<p><strong>Subtle motion</strong><br>The speaker looks at the camera, blinks naturally and keeps both hands still.</p>
</td>
<td width="50%" valign="top">
<!-- SLOT:gesture -->
<img src="assets/demo-gesture.svg" width="100%" alt="Explanatory hand gesture · video coming soon">
<!-- END:gesture -->
<p><strong>Explanatory gesture</strong><br>The speaker raises one hand to emphasize a point, then relaxes it.</p>
</td>
</tr>
</table>

<!-- SLOT:long-form | Optional. Add time-coded excerpts from a single continuous run and link the full recording. -->

## Architecture

<!-- SLOT:architecture -->
<p align="center"><img src="assets/architecture.svg" alt="Wan VAE, UMT5 and Wav2Vec2 condition a four-step DiT. A clean KV cache carries visual history. The decoder and source audio feed the MP4 encoder." width="100%"></p>
<!-- END:architecture -->

The [DiT](fmd_avatar/models/dit.py) takes four denoising steps, then commits the clean block to a bounded KV cache. The [streaming engine](fmd_avatar/engine.py) overlaps generation with decoding on separate CUDA streams. A CPU worker combines H.264 video and AAC audio into fragmented MP4.

| Reference | First generated block | Later blocks | Audio needed for the first full block |
|---|---:|---:|---:|
| Still image | 24 frames | 32 frames | 1.00 s |
| Clip with visual history | 32 frames | 32 frames | 1.33 s |

These durations describe the input audio window. Shorter utterances can start after the end-of-input signal. The last block is trimmed to the audio duration rounded up to a video frame.

## Model

<!-- SLOT:weights -->
| DiT checkpoint | Precision | File size | Hugging Face | ModelScope |
|---|---|---:|---|---|
| `avatar-fp8.safetensors` | FP8 W8A8 linear layers | 5.79 GiB | Pending | Pending |
<!-- END:weights -->

The checkpoint is merged and prequantized. Place it under `checkpoints/` and follow the [model layout](docs/models.md) for Wan VAE, UMT5, Wav2Vec2 and one video decoder. The size above covers the DiT file alone.

<details>
<summary>Verify the DiT file with SHA-256</summary>

```bash
echo "1d9decdf876c88155cb5f8feb03ab147f00be424047f5af41deb628438c109de  checkpoints/avatar-fp8.safetensors" | sha256sum -c -
```

</details>

<!-- SLOT:download | Add the download command after publication and verify the checksum against the hosted file. -->

## Quick start

Use Linux, Python 3.12 and an NVIDIA GPU with row-wise FP8 support. Run from the repository root. The FlashAttention build needs a compatible CUDA toolkit, compiler and PyTorch installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel packaging ninja psutil
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

Prepare the [model files](docs/models.md) under `checkpoints/`. Supply your own even-sized reference image and a mono PCM16 WAV at 16, 24 or 48 kHz. Start with 832 × 480. The paths below are examples.

```bash
python -m fmd_avatar.infer \
  --reference inputs/portrait.png --audio inputs/speech.wav \
  --prompt "The speaker gently nods once while speaking. Static camera." \
  --output outputs/speech.mp4
```

To vary motion between blocks, replace `--prompt "..."` with `--motion presenter_weighted --seed 42`. The alternative `--motion binary` switches between subtle speech and explanatory gestures.

### Streaming

Start the server in one terminal. Run the client in another terminal with the same environment active.

```bash
python -m fmd_avatar.server --reference inputs/portrait.png
```

```bash
python examples/stream.py --audio inputs/speech.wav --output outputs/stream.mp4 --pace
```

See the [WebSocket protocol](docs/streaming.md) for packet types, cancellation and timing.

## Performance

<!-- SLOT:benchmarks -->
Planned comparison at 832 × 480 on one GPU with LightVAE. Dashes mark measurements still to come. The 24 fps output setting describes playback speed.

| GPU | Self / cross attention | First fragment (ms) | Throughput (fps) | Peak VRAM (GiB) |
|---|---|---:|---:|---:|
| [H200](configs/h200.sh) | SageAttention2++ / FA3 | — | — | — |
| [RTX 5090](configs/rtx5090.sh) | FA2 / FA2 | — | — | — |
<!-- END:benchmarks -->

<details>
<summary>How to read these metrics</summary>

- **First fragment** measures time from the first ready audio window to the first encoded media fragment, before network transfer.
- **Throughput** counts emitted frames per second of wall time with audio supplied without pacing. The block-level `fps` log covers sampling and KV updates only.
- **Peak VRAM** measures peak GPU memory allocated by PyTorch during the generation session. Report the reference type, input duration, software versions and warm-up conditions with each result.

</details>

The default backend uses FA2. The H200 preset requires SageAttention and FlashAttention 3 extensions. See [acceleration options](docs/acceleration.md) for CUDA Graphs, Triton kernels, decoder selection and memory controls.

## Practical notes

- **Preparing inputs.** Use a reference with even dimensions. A clip needs at least 89 frames at 24 fps. Only its visual content is used. [Cache a reference](docs/models.md) to reuse it.
- **Running the server.** The example accepts one active session on loopback. It provides no authentication or TLS.
- **Reporting a problem.** Include the GPU, driver, PyTorch and CUDA versions, attention backend, input dimensions and a redacted error message. Keep private faces and voices out of public reports.

<!-- SLOT:citation | Add a verified BibTeX entry for the software release or paper. -->

## Acknowledgements and licensing

This work uses components from Wan, DiffSynth-Studio, LongLive and TAEHV. See [third-party notices](NOTICE.md) for attribution and bundled licenses.

<!-- SLOT:license -->
The project license is pending. Model weights and media have separate terms. Use only references and voices you have permission to use. Label generated footage when sharing it.
<!-- END:license -->
