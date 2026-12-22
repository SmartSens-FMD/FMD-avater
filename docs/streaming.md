# Streaming interface · 流式接口

Start the [local server](../fmd_avatar/server.py) with an image, clip or [cached reference](models.md). It binds to loopback and serves one active session at a time. A second connection receives HTTP 503 while busy. The example has no authentication or TLS.

```bash
python -m fmd_avatar.server --reference inputs/portrait.png --port 8080
```

Use [the example client](../examples/stream.py) in a second terminal. With `--pace`, the client sends 100 ms packets at playback speed.

```bash
python examples/stream.py --audio inputs/speech.wav --output outputs/stream.mp4 --pace
```

## Protocol

Open `ws://127.0.0.1:8080/stream`. Send a JSON text message followed by raw binary PCM packets.

```json
{"type":"start","sample_rate":24000,"seed":2026,"prompt":"The person speaks calmly to the camera."}
```

| Direction | Message | Payload |
|---|---|---|
| Client → server | `start` | Sample rate in Hz. Seed and motion prompt are optional |
| Client → server | Binary | Mono signed 16-bit little-endian PCM at 16000, 24000 or 48000 Hz, without WAV headers |
| Client → server | `{"type":"eof"}` | Finish input. Keep receiving output |
| Client → server | `{"type":"cancel"}` | Stop generation |
| Server → client | `init` | JSON metadata followed by one binary MP4 initialization segment |
| Server → client | `fragment` | JSON metadata followed by one binary media segment |
| Server → client | `done` or `error` | Final statistics or failure message |

Read and write concurrently. Append **all** binary messages in order, including any final fragment with zero video frames. Use `GET /health` to inspect readiness and selected backends. Each new session starts from the configured reference.

客户端需同时收发。首条消息指定采样率，后续二进制包直接发送单声道 PCM16LE。发送 `eof` 后继续读取，直至收到 `done`。按顺序拼接所有二进制段，包含只携带剩余音频的片段。

## Timing

For either an image or a video reference, each full V17 block consumes one second of audio and produces 24 frames. Shorter utterances can begin after EOF. The decoder emits up to eight frames at a time, so an eight-frame fragment does not imply eight-frame input latency.

`first_audio_to_first_fragment_s` starts when the first input window is ready. Per-block `fps` covers DiT sampling and the clean KV update. It excludes voice feature extraction, decoding, encoding, transport and playback.

图片和视频参考都按 1 秒语音生成一个完整块，每块 24 帧。首片统计从首个音频窗口就绪时开始。块级速度只统计 DiT 采样和 KV 提交，不能当作端到端帧率。
