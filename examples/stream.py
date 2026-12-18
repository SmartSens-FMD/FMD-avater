"""Send WAV audio in 100 ms packets while saving the returned fMP4 stream."""

import argparse
import asyncio
import json
from pathlib import Path

import aiohttp

from fmd_avatar.media.wav import open_wav


async def stream(args):
    async with (
        aiohttp.ClientSession() as client,
        client.ws_connect(args.url, max_msg_size=16 * 1024**2) as ws,
    ):
        with open_wav(args.audio) as source:
            rate = source.getframerate()
            await ws.send_json({"type": "start", "sample_rate": rate, "prompt": args.prompt})

            async def send():
                while packet := source.readframes(rate // 10):
                    await ws.send_bytes(packet)
                    if args.pace:
                        await asyncio.sleep(len(packet) / (2 * rate))
                await ws.send_json({"type": "eof"})

            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("xb") as output:
                async with asyncio.TaskGroup() as tasks:
                    sender = tasks.create_task(send())
                    while True:
                        meta = await ws.receive_json()
                        if meta["type"] == "error":
                            raise RuntimeError(meta["error"])
                        if meta["type"] == "done":
                            sender.cancel()
                            print(json.dumps(meta["stats"], indent=2))
                            break
                        output.write(await ws.receive_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8080/stream")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--pace", action="store_true", help="Send at playback speed")
    asyncio.run(stream(parser.parse_args()))
