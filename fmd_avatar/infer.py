"""Generate a fragmented MP4 from a reference and a mono PCM16 WAV."""

import argparse
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .engine import A2VEngine
from .media.wav import open_wav


def render(engine, source, output, **options):
    pcm = queue.Queue(maxsize=32)
    cancel = threading.Event()
    rate = source.getframerate()

    def feed():
        try:
            while not cancel.is_set():
                data = source.readframes(rate // 10)
                while not cancel.is_set():
                    try:
                        pcm.put(data or None, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if not data:
                    break
        except BaseException:
            cancel.set()
            raise

    with ThreadPoolExecutor(max_workers=1) as pool:
        reader = pool.submit(feed)
        try:
            stats = engine.run_stream_session(
                pcm_queue=pcm,
                cancel_event=cancel,
                sample_rate=rate,
                on_init=lambda mime, data, meta: output.write(data),
                on_fragment=lambda data, meta: output.write(data),
                **options,
            )
        finally:
            cancel.set()
        reader.result()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--prompt")
    control.add_argument("--motion", choices=["binary", "presenter_weighted"])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists. Choose another filename.")
    with open_wav(args.audio) as source:
        engine = A2VEngine(args.device)
        engine.load_reference(args.reference)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as output:
            stats = render(
                engine,
                source,
                output,
                prompt=args.prompt,
                seed=args.seed,
                random_chunk_prompts=bool(args.motion),
                chunk_prompt_policy=args.motion or "binary",
            )
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
