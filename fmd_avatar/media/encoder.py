"""Incremental H.264 + AAC encoder."""

import io
from fractions import Fraction

import numpy as np

from .fragments import boxes
from .fragments import stamp_fragment as _stamp_fragment
from .fragments import track_timescales as _track_timescales


class InMemoryFMP4Encoder:
    """Persistent in-memory PyAV H.264 + AAC zero-gap fMP4 streamer (zero disk I/O)."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: int = 24,
        sample_rate: int = 24000,
        crf: int = 15,
        maxrate_kbps: int = 12000,
        buffer_kbits: int = 6000,
    ):
        import av

        self.av = av
        self.width = width
        self.height = height
        self.fps = fps
        self.rate = sample_rate
        self.video_cursor = 0
        self.audio_cursor = 0
        self.sequence = 0
        self.init_bytes: bytes | None = None
        self.mime: str | None = None
        self.video_extra: bytes | None = None
        self.scales = None
        self.pending_pcm = np.empty(0, dtype=np.float32)
        self.closed = False

        # Persistent H.264 encoder (zerolatency, bt709, natural 2s GOP without 8-frame forced-IDR pulsing)
        self.vcodec = av.CodecContext.create("libx264", "w")
        self.vcodec.width = width
        self.vcodec.height = height
        self.vcodec.pix_fmt = "yuv420p"
        self.vcodec.time_base = Fraction(1, fps)
        self.vcodec.framerate = Fraction(fps, 1)
        self.vcodec.color_range = 1
        self.vcodec.colorspace = 1
        self.vcodec.color_primaries = 1
        self.vcodec.color_trc = 13  # iec61966-2-1 (sRGB)
        self.vcodec.thread_count = 4
        keyint = fps * 2
        self.vcodec.options = {
            "preset": "veryfast",
            "tune": "zerolatency",
            "profile": "high",
            "crf": str(crf),
            "maxrate": f"{maxrate_kbps}k",
            "bufsize": f"{buffer_kbits}k",
            "x264-params": f"keyint={keyint}:min-keyint={fps}:scenecut=0:ipratio=1.05:repeat-headers=1",
        }
        self.vcodec.open()

        # Persistent AAC encoder
        self.acodec = av.CodecContext.create("aac", "w")
        self.acodec.sample_rate = sample_rate
        self.acodec.layout = "mono"
        self.acodec.format = "fltp"
        self.acodec.bit_rate = 64000
        self.acodec.time_base = Fraction(1, sample_rate)
        self.acodec.open()

    def _encode_video_packets(self, rgb_frames: np.ndarray) -> list:
        packets = []
        for idx, img in enumerate(rgb_frames):
            frame = self.av.VideoFrame.from_ndarray(img, format="rgb24").reformat(
                format="yuv420p",
                src_colorspace="ITU709",
                dst_colorspace="ITU709",
                src_color_range="JPEG",
                dst_color_range="MPEG",
            )
            frame.pts = self.video_cursor + idx
            if self.video_cursor == 0 and idx == 0:
                frame.pict_type = "I"
            packets.extend(self.vcodec.encode(frame))
        self.video_cursor += len(rgb_frames)
        return packets

    def _encode_audio_packets(self, pcm: np.ndarray, final: bool = False) -> list:
        if len(pcm):
            self.pending_pcm = np.concatenate([self.pending_pcm, pcm.astype(np.float32, copy=False)])
        packets = []
        frame_size = self.acodec.frame_size
        while len(self.pending_pcm) >= frame_size or (final and len(self.pending_pcm)):
            n = frame_size
            chunk = self.pending_pcm[:n]
            self.pending_pcm = self.pending_pcm[n:]
            if len(chunk) < n:
                chunk = np.pad(chunk, (0, n - len(chunk)))
            af = self.av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
            af.sample_rate = self.rate
            af.time_base = Fraction(1, self.rate)
            af.pts = self.audio_cursor
            self.audio_cursor += n
            packets.extend(self.acodec.encode(af))
        if final:
            packets.extend(self.acodec.encode(None))
        return [p for p in packets if p.pts is not None and p.pts >= 0]

    def _mux_fragment(self, vpackets: list, apackets: list) -> tuple[bytes | None, str, bytes]:
        buf = io.BytesIO()
        with self.av.open(
            buf,
            "w",
            format="mp4",
            options={
                "movflags": "empty_moov+default_base_moof+frag_custom+write_colr",
                "avoid_negative_ts": "disabled",
                "use_editlist": "0",
                "flush_packets": "1",
            },
        ) as out:
            vstream = out.add_stream("h264", rate=self.fps)
            vstream.width = self.width
            vstream.height = self.height
            vstream.pix_fmt = "yuv420p"
            vstream.time_base = Fraction(1, self.fps)
            vstream.codec_context.color_range = self.vcodec.color_range
            vstream.codec_context.colorspace = self.vcodec.colorspace
            vstream.codec_context.color_primaries = self.vcodec.color_primaries
            vstream.codec_context.color_trc = self.vcodec.color_trc
            if self.vcodec.extradata:
                vstream.codec_context.extradata = self.vcodec.extradata

            astream = out.add_stream("aac", rate=self.rate)
            astream.codec_context.layout = "mono"
            astream.codec_context.format = "fltp"
            astream.codec_context.bit_rate = 64000
            astream.codec_context.extradata = self.acodec.extradata
            astream.time_base = Fraction(1, self.rate)

            all_pkts = []
            v_first = None
            for p in vpackets:
                if p.dts is None:
                    continue
                if v_first is None:
                    v_first = Fraction(p.dts) * p.time_base
                p.stream = vstream
                all_pkts.append(p)
            a_first = None
            for p in apackets:
                if p.dts is None:
                    continue
                if a_first is None:
                    a_first = Fraction(p.dts) * p.time_base
                p.stream = astream
                all_pkts.append(p)
            all_pkts.sort(key=lambda p: Fraction(p.dts) * p.time_base)
            for p in all_pkts:
                out.mux(p)

        raw = buf.getvalue()
        parts = list(boxes(raw))
        init = b"".join(data for kind, data in parts if kind in (b"ftyp", b"moov"))
        media = b"".join(data for kind, data in parts if kind in (b"moof", b"mdat"))
        if not media:
            return None, self.mime or "", b""

        emitted_init = None
        if self.init_bytes is None:
            self.init_bytes = init
            self.scales = _track_timescales(init)
            extra = self.vcodec.extradata or b"\x01\x64\x00\x28"
            self.mime = f'video/mp4; codecs="avc1.{extra[1:4].hex().upper()}, mp4a.40.2"'
            emitted_init = init

        scales = _track_timescales(init)
        starts = {}
        for handler, first in ((b"vide", v_first), (b"soun", a_first)):
            if first is not None and handler in scales:
                track_id, scale = scales[handler]
                starts[track_id] = int(first * scale)
        media, self.sequence = _stamp_fragment(media, starts, self.sequence)
        return emitted_init, self.mime, media

    def append(
        self, rgb_frames: np.ndarray, pcm_float32: np.ndarray | None = None
    ) -> tuple[bytes | None, str, bytes]:
        if self.closed:
            raise RuntimeError("FMP4 encoder already closed")
        n_frames = len(rgb_frames)
        expected_samples = (
            self.video_cursor + n_frames
        ) * self.rate // self.fps - self.video_cursor * self.rate // self.fps
        if pcm_float32 is None or len(pcm_float32) == 0:
            pcm = np.zeros(expected_samples, dtype=np.float32)
        else:
            pcm = pcm_float32
        vpkts = self._encode_video_packets(rgb_frames)
        apkts = self._encode_audio_packets(pcm, final=False)
        return self._mux_fragment(vpkts, apkts)

    def finish(self) -> bytes:
        if self.closed:
            return b""
        self.closed = True
        vpkts = list(self.vcodec.encode(None))
        apkts = self._encode_audio_packets(np.empty(0, dtype=np.float32), final=True)
        if not vpkts and not apkts:
            return b""
        _, _, media = self._mux_fragment(vpkts, apkts)
        return media
