"""PCM input shared by local and streaming examples."""

import wave
from contextlib import contextmanager


@contextmanager
def open_wav(path):
    with wave.open(str(path), "rb") as source:
        if (
            source.getnchannels() != 1
            or source.getsampwidth() != 2
            or source.getframerate() not in (16000, 24000, 48000)
            or not source.getnframes()
        ):
            raise ValueError("Expected nonempty mono PCM16 WAV at 16, 24 or 48 kHz")
        yield source
