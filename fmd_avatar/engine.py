"""Single-GPU PCM-to-fMP4 engine with overlapping sampling, decoding and encoding."""

from __future__ import annotations

import gc
import math
import os
import queue
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.signal import resample_poly
from transformers import Wav2Vec2Processor

from .acceleration.attention import attention_backend, flash_backend_name
from .media.encoder import InMemoryFMP4Encoder
from .media.vae import LightVAEDecoder, TAEDecoder, lightvae_checkpoint
from .models.audio import WanS2VAudioEncoder
from .models.dit import AvatarFP8DiT, new_kv_cache
from .models.text import TextEncoder
from .paths import FP8_PATH, MODELS_ROOT
from .prompts import (
    DEFAULT_SPEAKING_PROMPT,
    LISTENING_SPEAKING_PROMPT,
    NO_ACTION_SPEAKING_PROMPT,
    NODDING_SPEAKING_PROMPT,
    THINKING_SPEAKING_PROMPT,
    random_speaking_prompt,
)
from .reference import load_reference
from .schedule import BLOCK_FRAMES, BLOCK_LATENTS, FPS, PREFIX_LATENTS


class A2VEngine:
    """Single-GPU streaming A2V engine: PCM16 chunks in -> up to 8-frame fMP4 fragments out."""

    def __init__(self, device: str = "cuda:0", use_cuda_graph: bool | None = None):
        if not FP8_PATH.is_file():
            raise FileNotFoundError(
                f"Missing merged FP8 checkpoint at {FP8_PATH}. "
                "Set AVATAR_A2V_CHECKPOINT to the model file or see docs/models.md."
            )
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        if use_cuda_graph is None:
            use_cuda_graph = os.environ.get("A2V_CUDA_GRAPH", "1") == "1"

        self.lock = threading.Lock()
        self.dit_stream = torch.cuda.Stream(device=self.device, priority=0)
        self.tae_stream = torch.cuda.Stream(device=self.device, priority=-1)
        self._tae_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="a2v-decode")
        self._enc_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="a2v-encode")
        self.dit = AvatarFP8DiT.from_fp8_checkpoint(
            FP8_PATH, device=self.device, use_cuda_graph=use_cuda_graph
        )
        self.offload_t5 = os.getenv("A2V_OFFLOAD_T5", "1") == "1"
        self._cond_cache: dict[str, torch.Tensor] = {}
        self._cond_lock = threading.Lock()
        self._silence = {}
        self.text = TextEncoder().to(torch.bfloat16).eval()
        if not self.offload_t5:
            self.text = self.text.to(self.device)

        wavdir = MODELS_ROOT / "wav2vec2-large-xlsr-53-english"
        self.audio = WanS2VAudioEncoder()
        self.audio.model.load_state_dict(load_file(str(wavdir / "model.safetensors")), strict=True)
        self.audio.to(self.device, torch.float32).eval().requires_grad_(False)
        self.processor = Wav2Vec2Processor.from_pretrained(str(wavdir), local_files_only=True)

        self.decoder = os.getenv("A2V_DECODER", "auto")
        if self.decoder == "auto":
            self.decoder = "lightvae" if lightvae_checkpoint().is_file() else "tae"
        if self.decoder == "lightvae":
            self.tae = LightVAEDecoder(self.device)
        elif self.decoder == "tae":
            dtype = torch.bfloat16 if os.getenv("A2V_TAE_BF16") == "1" else torch.float32
            self.tae = TAEDecoder(device=self.device, dtype=dtype)
        else:
            raise ValueError("A2V_DECODER must be auto, lightvae or tae")

        self.avatar: dict | None = None
        self.fixed_cache: dict | None = None
        self.ready = False

        torch.cuda.synchronize(self.device)

    def info(self):
        return {
            "ready": self.ready,
            "weights": "fp8",
            "model": "FMD-Avatar",
            "block_latents": BLOCK_LATENTS,
            "block_frames": BLOCK_FRAMES,
            "decoder": self.decoder,
            "precision": "fp8_w8a8",
            "quantized_layers": self.dit.quantized_layers,
            "self_attention": attention_backend(),
            "cross_attention": flash_backend_name(),
            "cuda_graph": self.dit.use_cuda_graph,
            "captured_graphs": len(self.dit._graphs),
            "fps": FPS,
            "fragment_frames": 8,
        }

    def _precompute_conditionings(self, prompts) -> None:
        unique = list(dict.fromkeys(prompts))
        with self._cond_lock:
            missing = [p for p in unique if p not in self._cond_cache]
            if not missing:
                return

            def encode(device):
                with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
                    for prompt in missing:
                        if prompt in self._cond_cache:
                            continue
                        if len(self._cond_cache) >= 64:
                            self._cond_cache.clear()
                        emb = self.text(text_prompts=[prompt])["prompt_embeds"].detach()
                        self._cond_cache[prompt] = emb.to(self.device, torch.bfloat16)

            if not self.offload_t5:
                encode(self.device)
                return
            # Keep enough headroom for T5 parameters and the prompt activations.
            if torch.cuda.mem_get_info(self.device)[0] >= 12 * 2**30:
                try:
                    self.text.to(self.device)
                    encode(self.device)
                    return
                except torch.cuda.OutOfMemoryError:
                    pass
                finally:
                    torch.cuda.current_stream(self.device).synchronize()
                    self.text.to("cpu")
                    gc.collect()
                    torch.cuda.empty_cache()
            encode(torch.device("cpu"))

    def conditioning(self, prompt: str) -> torch.Tensor:
        cached = self._cond_cache.get(prompt)
        if cached is not None:
            return cached
        self._precompute_conditionings((prompt,))
        return self._cond_cache[prompt]

    def audio_features(self, pcm_f32: np.ndarray, rate: int, target_frames: int) -> torch.Tensor:
        audio = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        if rate != 16000:
            div = math.gcd(rate, 16000)
            audio = resample_poly(audio, 16000 // div, rate // div).astype(np.float32)
        if len(audio) < 640:
            audio = np.pad(audio, (0, 640 - len(audio)))
        return self.audio.get_audio_feats_for_full_clip(
            audio,
            16000,
            self.processor,
            target_frames=target_frames,
            dtype=torch.float32,
            device=self.device,
        ).to(torch.bfloat16)

    def silence(self, frames: int) -> torch.Tensor:
        if frames not in self._silence:
            zeros = np.zeros(max(640, frames * 16000 // FPS), np.float32)
            self._silence[frames] = self.audio_features(zeros, 16000, frames)
        return self._silence[frames]

    @torch.inference_mode()
    def load_reference(self, path):
        """Encode once, optionally cache clean visual history for a reference clip."""
        with self.lock, torch.cuda.device(self.device), torch.cuda.stream(self.dit_stream):
            self.ready = False
            self.tae.reset()
            self.dit.clear_caches()
            self.fixed_cache = None
            self.avatar = None
            data = load_reference(path, self.device)
            z = data["latents"].to(self.device, torch.bfloat16)
            data["reference"] = z[:, :, :1]
            self._precompute_conditionings(
                [
                    DEFAULT_SPEAKING_PROMPT,
                    NO_ACTION_SPEAKING_PROMPT,
                    LISTENING_SPEAKING_PROMPT,
                    NODDING_SPEAKING_PROMPT,
                    THINKING_SPEAKING_PROMPT,
                ]
            )
            if z.shape[2] > 1:
                data["visual_context"] = self.conditioning(
                    "The person faces the camera calmly with closed lips. Static camera."
                )
                self.fixed_cache = new_kv_cache(
                    in_pool=False, cpu_offload=os.getenv("A2V_FIXED_KV_CPU", "1") == "1"
                )
                self.dit.predict(
                    z[:, :, 1 : 1 + BLOCK_LATENTS],
                    data["reference"],
                    data["visual_context"],
                    self.silence(BLOCK_FRAMES),
                    self.fixed_cache,
                    [0.0],
                    role="commit_clean",
                )
            self.dit_stream.synchronize()
            self.avatar = data
            self.ready = True

    def _prime_decoder(self, data):
        self.tae.reset()
        # Consume the reference or recent visual context without emitting it.
        prime = data["latents"][:, :, -BLOCK_LATENTS:].to(self.device)
        for part in prime.split(2, dim=2):
            self.tae.decode(part)

    @torch.inference_mode()
    def run_stream_session(
        self,
        *,
        prompt: str | None = None,
        sample_rate: int = 24000,
        seed: int = 2026,
        random_chunk_prompts: bool = False,
        chunk_prompt_policy: str = "binary",
        pcm_queue: queue.Queue,
        cancel_event: threading.Event,
        on_init: Callable[[str, bytes, dict], None],
        on_fragment: Callable[[bytes, dict], None],
    ) -> dict:
        """Consume streaming PCM16 chunks, emit 8-frame fMP4 micro-fragments with dual-stream overlap."""
        if not self.ready or self.avatar is None:
            raise RuntimeError("Avatar is not loaded")
        av_data = self.avatar
        width, height = av_data["width"], av_data["height"]
        speak_prompt = prompt or DEFAULT_SPEAKING_PROMPT
        t_session0 = time.perf_counter()

        tae_queue: queue.Queue = queue.Queue(maxsize=4)
        enc_queue: queue.Queue = queue.Queue(maxsize=12)
        pipeline_error: list[Exception] = []
        stopped = threading.Event()

        def send(channel, item):
            # Never wait forever on a full queue whose consumer has failed.
            while not stopped.is_set():
                try:
                    channel.put(item, timeout=0.05)
                    return
                except queue.Full:
                    if cancel_event.is_set():
                        stopped.set()

        def receive(channel):
            while not stopped.is_set():
                try:
                    return channel.get(timeout=0.05)
                except queue.Empty:
                    continue
            return None

        emitted_frames = 0
        init_sent = False
        first_frag_time: list[float] = []

        def encoder_loop():
            nonlocal init_sent, emitted_frames
            try:
                while True:
                    item = receive(enc_queue)
                    if item is None:
                        final_bytes = muxer.finish()
                        if final_bytes:
                            on_fragment(final_bytes, {"phase": "eos", "frames": 0, "bytes": len(final_bytes)})
                        break
                    rgb_slice, pcm_slice, meta = item
                    if cancel_event.is_set():
                        continue
                    init_bytes, mime, media_bytes = muxer.append(rgb_slice, pcm_slice)
                    if init_bytes is not None and not init_sent:
                        init_sent = True
                        on_init(mime, init_bytes, {"width": width, "height": height, "fps": FPS})
                    if media_bytes:
                        if not first_frag_time:
                            first_frag_time.append(time.perf_counter())
                        n_f = int(meta.get("frames", len(rgb_slice)))
                        emitted_frames += n_f
                        on_fragment(media_bytes, meta)
            except Exception as exc:  # noqa: BLE001 - propagate worker errors to the session thread
                pipeline_error.append(exc)
                stopped.set()

        sub0_decoded = threading.Event()

        def tae_loop():
            """Dedicated high-priority CUDA stream worker: decodes 2-latent (8-frame) micro-slices in native decoder RGB domain."""
            try:
                torch.cuda.set_device(self.device)
                with torch.inference_mode(), torch.cuda.stream(self.tae_stream):
                    self._prime_decoder(av_data)
                    while True:
                        item = receive(tae_queue)
                        if item is None:
                            break
                        latent, ev_d0, ready_ev, chunk_pcm, valid_frames, c_idx, base_frame = item
                        if cancel_event.is_set():
                            sub0_decoded.set()
                            continue
                        self.tae_stream.wait_event(ready_ev)
                        lat_n = latent.shape[2]
                        for sub_idx, s in enumerate(range(0, lat_n, 2)):
                            if cancel_event.is_set():
                                break
                            f0 = s * 4
                            if f0 >= valid_frames:
                                break
                            t_v0 = time.perf_counter()
                            sub_rgb = self.tae.decode_rgb(latent[:, :, s : s + 2], width, height)
                            tae_ms = round((time.perf_counter() - t_v0) * 1000.0, 2)
                            dit_s = 0.0
                            if sub_idx == 0:
                                sub0_decoded.set()
                                dit_s = round(ev_d0.elapsed_time(ready_ev) / 1000.0, 4)
                            take = min(8, valid_frames - f0)
                            sub_rgb = sub_rgb[:take]
                            base_sample = base_frame * sample_rate // FPS
                            p0 = (base_frame + f0) * sample_rate // FPS - base_sample
                            p1 = (base_frame + f0 + take) * sample_rate // FPS - base_sample
                            sub_pcm = chunk_pcm[p0:p1]
                            send(
                                enc_queue,
                                (
                                    sub_rgb,
                                    sub_pcm,
                                    {
                                        "phase": "video",
                                        "chunk_index": c_idx,
                                        "sub_index": sub_idx,
                                        "frames": take,
                                        "dit_s": dit_s,
                                        "tae_ms": tae_ms,
                                    },
                                ),
                            )
            except Exception as exc:  # noqa: BLE001 - propagate worker errors to the session thread
                pipeline_error.append(exc)
                stopped.set()
            finally:
                sub0_decoded.set()
                send(enc_queue, None)
                self.tae.reset()

        enc_future = None
        tae_future = None

        stats = {"chunks": [], "cancelled": False}
        generated_frames = 0
        pcm_buf = np.empty(0, dtype=np.float32)
        pcm16k_buf = np.empty(0, dtype=np.float32)
        left16k_ctx = np.empty(0, dtype=np.float32)
        max_left_frames = max(0, int(os.getenv("A2V_AUDIO_LEFT_FRAMES", "36")))
        max_right_frames = FPS // 2
        eof = False
        chunk_idx = 0
        first_audio_ready_t: float | None = None

        def pull_pcm(need_samples: int, r_up: int, r_down: int):
            nonlocal pcm_buf, pcm16k_buf, eof, first_audio_ready_t
            # Only wait for the current block. Drain already queued lookahead and EOF
            # so a complete final block can select the closing prompt.
            limit = need_samples + max_right_frames * sample_rate // FPS
            new_parts = []
            while (
                len(pcm_buf) + sum(len(x) for x in new_parts) <= limit
                and not eof
                and not cancel_event.is_set()
            ):
                if pipeline_error:
                    raise pipeline_error[0]
                waiting = len(pcm_buf) + sum(len(x) for x in new_parts) < need_samples
                try:
                    raw = pcm_queue.get(timeout=0.05) if waiting else pcm_queue.get_nowait()
                except queue.Empty:
                    if not waiting:
                        break
                    continue
                if raw is None:
                    eof = True
                    break
                if isinstance(raw, (bytes, bytearray, memoryview)):
                    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                else:
                    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
                if len(arr):
                    new_parts.append(arr)
            if new_parts:
                added = np.concatenate(new_parts) if len(new_parts) > 1 else new_parts[0]
                pcm_buf = np.concatenate([pcm_buf, added]) if len(pcm_buf) else added
                added_16k = added if r_up == r_down else resample_poly(added, r_up, r_down).astype(np.float32)
                pcm16k_buf = np.concatenate([pcm16k_buf, added_16k]) if len(pcm16k_buf) else added_16k
            if first_audio_ready_t is None and (len(pcm_buf) >= need_samples or (eof and len(pcm_buf) > 0)):
                first_audio_ready_t = time.perf_counter()

        with self.lock, torch.cuda.device(self.device), torch.cuda.stream(self.dit_stream):
            try:
                if cancel_event.is_set():
                    return dict(stats, cancelled=True)
                if av_data is not self.avatar:
                    raise ValueError("Reference changed before session start")
                speak_cond = self.conditioning(speak_prompt)
                main_stream = self.dit_stream
                cache = self.dit.start_turn_cache(self.fixed_cache) if self.fixed_cache else new_kv_cache()
                if sample_rate not in (16000, 24000, 48000):
                    raise ValueError("Unsupported PCM sample rate")
                div16 = math.gcd(sample_rate, 16000)
                r_up, r_down = 16000 // div16, sample_rate // div16
                max_left_16k = (max_left_frames * 16000) // FPS
                muxer = InMemoryFMP4Encoder(width=width, height=height, fps=FPS, sample_rate=sample_rate)
                enc_future = self._enc_executor.submit(encoder_loop)
                tae_future = self._tae_executor.submit(tae_loop)

                # Prepare recent visual history concurrently with decoder initialization.
                if self.fixed_cache:
                    for start in range(1 + BLOCK_LATENTS, PREFIX_LATENTS, BLOCK_LATENTS):
                        z = av_data["latents"][:, :, start : start + BLOCK_LATENTS].to(
                            self.device, torch.bfloat16
                        )
                        self.dit.predict(
                            z,
                            av_data["reference"],
                            av_data["visual_context"],
                            self.silence(BLOCK_FRAMES),
                            cache,
                            [0.0],
                            role="commit_clean",
                        )

                gen = torch.Generator(device=self.device).manual_seed(seed)
                prompt_rng = random.Random(seed) if random_chunk_prompts else None
                pending_timing: tuple | None = None

                def flush_pending_timing():
                    nonlocal pending_timing
                    if pending_timing is None:
                        return
                    p_idx, p_valid, p_frames, p_d0, p_d1, p_k0, p_k1 = pending_timing
                    pending_timing = None
                    p_k1.synchronize()
                    t_dit = p_d0.elapsed_time(p_d1) / 1000.0
                    t_kv = p_k0.elapsed_time(p_k1) / 1000.0 if p_k0 is not None else 0.0
                    stats["chunks"].append(
                        {
                            "chunk": p_idx,
                            "frames": p_valid,
                            "dit_s": round(t_dit, 4),
                            "kv_s": round(t_kv, 4),
                            "fps": round(p_frames / max(t_dit + t_kv, 1e-6), 2),
                        }
                    )

                while not cancel_event.is_set():
                    if pipeline_error:
                        raise pipeline_error[0]
                    lat_n = BLOCK_LATENTS
                    frame_n = BLOCK_FRAMES
                    end_frame = generated_frames + frame_n
                    start_sample = generated_frames * sample_rate // FPS
                    need_samples = end_frame * sample_rate // FPS - start_sample
                    need_16k = end_frame * 16000 // FPS - generated_frames * 16000 // FPS
                    pull_pcm(need_samples, r_up, r_down)
                    flush_pending_timing()
                    if cancel_event.is_set():
                        stats["cancelled"] = True
                        break
                    if len(pcm_buf) == 0 and eof:
                        break

                    if len(pcm_buf) >= need_samples:
                        chunk_pcm = pcm_buf[:need_samples]
                        pcm_buf = pcm_buf[need_samples:]
                        valid_frames = frame_n
                    else:
                        valid_frames = (
                            math.ceil((start_sample + len(pcm_buf)) * FPS / sample_rate) - generated_frames
                        )
                        chunk_pcm = np.pad(pcm_buf, (0, need_samples - len(pcm_buf)))
                        pcm_buf = np.empty(0, dtype=np.float32)

                    if len(pcm16k_buf) >= need_16k:
                        chunk_16k = pcm16k_buf[:need_16k]
                        pcm16k_buf = pcm16k_buf[need_16k:]
                    else:
                        chunk_16k = np.pad(pcm16k_buf, (0, need_16k - len(pcm16k_buf)))
                        pcm16k_buf = np.empty(0, dtype=np.float32)

                    ctx_frames = round(len(left16k_ctx) * FPS / 16000) if len(left16k_ctx) else 0
                    avail_right_frames = min(max_right_frames, (len(pcm16k_buf) * FPS) // 16000)
                    right_16k = (avail_right_frames * 16000) // FPS
                    if ctx_frames > 0 or avail_right_frames > 0:
                        parts_a = []
                        if ctx_frames > 0:
                            parts_a.append(left16k_ctx)
                        parts_a.append(chunk_16k)
                        if avail_right_frames > 0:
                            parts_a.append(pcm16k_buf[:right_16k])
                        full_16k = np.concatenate(parts_a)
                        total_f = ctx_frames + frame_n + avail_right_frames
                        feats = self.audio_features(full_16k, 16000, total_f)[
                            ..., ctx_frames : ctx_frames + frame_n
                        ]
                    else:
                        feats = self.audio_features(chunk_16k, 16000, frame_n)
                    if max_left_16k:
                        left16k_ctx = np.concatenate([left16k_ctx, chunk_16k])[-max_left_16k:].copy()

                    # Select per-chunk prompt when random_chunk_prompts is enabled
                    is_final_chunk = eof and len(pcm_buf) == 0
                    if prompt_rng is not None:
                        _, chunk_prompt = random_speaking_prompt(
                            prompt_rng, final_audio_chunk=is_final_chunk, policy=chunk_prompt_policy
                        )
                        chunk_cond = self.conditioning(chunk_prompt)
                    else:
                        chunk_cond = speak_cond

                    # Stage 1a: 4-step FP8 DiT sampling on main_stream
                    ev_d0 = torch.cuda.Event(enable_timing=True)
                    ev_d1 = torch.cuda.Event(enable_timing=True)
                    ev_d0.record(main_stream)
                    latent = self.dit.sample_chunk(
                        av_data["reference"],
                        cache,
                        chunk_cond,
                        feats,
                        lat_n,
                        gen,
                        cancel_check=cancel_event.is_set,
                    )
                    if latent is None or cancel_event.is_set():
                        stats["cancelled"] = True
                        break
                    ev_d1.record(main_stream)

                    # Hand off immediately via GPU-side event dependency (zero CPU stream sync stall!)
                    latent.record_stream(self.tae_stream)
                    out_pcm = chunk_pcm.copy()
                    if chunk_idx == 0:
                        sub0_decoded.clear()
                    send(
                        tae_queue, (latent, ev_d0, ev_d1, out_pcm, valid_frames, chunk_idx, generated_frames)
                    )
                    generated_frames = end_frame
                    if chunk_idx == 0:
                        sub0_decoded.wait(timeout=0.5)

                    # Only clean samples enter the sliding history.
                    ev_k0 = None
                    ev_k1 = ev_d1
                    if not cancel_event.is_set():
                        ev_k0 = torch.cuda.Event(enable_timing=True)
                        ev_k1 = torch.cuda.Event(enable_timing=True)
                        ev_k0.record(main_stream)
                        self.dit.predict(
                            latent, av_data["reference"], chunk_cond, feats, cache, [0.0], role="commit_clean"
                        )
                        ev_k1.record(main_stream)

                    pending_timing = (chunk_idx, valid_frames, frame_n, ev_d0, ev_d1, ev_k0, ev_k1)
                    chunk_idx += 1
                    if eof and len(pcm_buf) == 0:
                        break

                flush_pending_timing()

                if pipeline_error:
                    raise pipeline_error[0]
                # Ensure tae_stream finishes using avatar buffers before releasing engine lock
                send(tae_queue, None)
                tae_future.result(timeout=60)
            finally:
                if tae_future is not None and not tae_future.done():
                    stopped.set()
                    tae_future.result(timeout=30)
                if enc_future is not None:
                    if tae_future is None:
                        send(enc_queue, None)
                    enc_future.result(timeout=30)

        if pipeline_error:
            raise pipeline_error[0]
        stats["cancelled"] = stats["cancelled"] or cancel_event.is_set()
        stats["emitted_frames"] = emitted_frames
        if first_audio_ready_t is not None and first_frag_time:
            stats["first_audio_to_first_fragment_s"] = round(first_frag_time[0] - first_audio_ready_t, 4)
        stats["total_seconds"] = round(time.perf_counter() - t_session0, 4)
        return stats
