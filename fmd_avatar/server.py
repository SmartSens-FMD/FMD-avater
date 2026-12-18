"""Single-session WebSocket example. The reference stays local to the server."""

import argparse
import asyncio
import json
import logging
import queue
import threading
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

from aiohttp import WSMsgType, web

from .engine import A2VEngine


def create_app(engine):
    app = web.Application()
    busy = asyncio.Lock()

    async def health(request):
        return web.json_response({**engine.info(), "busy": busy.locked()})

    async def stream(request):
        if busy.locked():
            raise web.HTTPServiceUnavailable(text="The engine is busy")
        async with busy:
            ws = web.WebSocketResponse(max_msg_size=256 * 1024, receive_timeout=60)
            await ws.prepare(request)
            try:
                await session(engine, ws)
            except (ValueError, TypeError, TimeoutError) as exc:
                if not ws.closed:
                    await ws.send_json({"type": "error", "error": str(exc) or "Receive timeout"})
            except ConnectionError:
                pass
            except Exception:
                logging.getLogger(__name__).exception("Generation failed")
                if not ws.closed:
                    await ws.send_json({"type": "error", "error": "Generation failed"})
            finally:
                await ws.close()
            return ws

    app.router.add_get("/health", health)
    app.router.add_get("/stream", stream)
    return app


async def session(engine, ws):
    start = await ws.receive_json()
    if not isinstance(start, dict) or start.get("type") != "start":
        raise ValueError("Expected a start message")
    rate = int(start.get("sample_rate", 24000))
    if rate not in (16000, 24000, 48000):
        raise ValueError("Unsupported sample rate")
    prompt = start.get("prompt")
    if prompt is not None and (not isinstance(prompt, str) or len(prompt) > 4096):
        raise ValueError("Invalid prompt")
    seed = int(start.get("seed", 2026))
    pcm = queue.Queue(maxsize=32)
    cancel = threading.Event()
    loop = asyncio.get_running_loop()

    async def receive():
        ended = False
        while not ws.closed:
            msg = await ws.receive(timeout=3600 if ended else 60)
            if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                break
            if msg.type == WSMsgType.TEXT:
                control = json.loads(msg.data)
                if control == {"type": "cancel"}:
                    cancel.set()
                    return
                if control != {"type": "eof"} or ended:
                    raise ValueError("Expected eof or cancel")
                ended = True
                packet = None
            elif msg.type == WSMsgType.BINARY and not ended and len(msg.data) % 2 == 0:
                packet = msg.data
            else:
                raise ValueError("Expected PCM16 bytes")
            while pcm.full() and not cancel.is_set():
                await asyncio.sleep(0.01)
            if cancel.is_set():
                return
            pcm.put_nowait(packet)
        cancel.set()

    async def send(meta, data):
        await ws.send_json(meta)
        await ws.send_bytes(data)

    def emit(meta, data):
        if cancel.is_set():
            return
        sent = asyncio.run_coroutine_threadsafe(send(meta, data), loop)
        try:
            sent.result(timeout=30)
        except FutureTimeout:
            sent.cancel()
            raise

    receiver = asyncio.create_task(receive())
    worker = asyncio.create_task(
        asyncio.to_thread(
            engine.run_stream_session,
            sample_rate=rate,
            seed=seed,
            prompt=prompt,
            pcm_queue=pcm,
            cancel_event=cancel,
            on_init=lambda mime, data, meta: emit(dict(type="init", mime=mime, **meta), data),
            on_fragment=lambda data, meta: emit(dict(type="fragment", **meta), data),
        )
    )
    try:
        await asyncio.wait([worker, receiver], return_when=asyncio.FIRST_COMPLETED)
        if receiver.done():
            receiver.result()
        stats = await asyncio.shield(worker)
        if not ws.closed:
            await ws.send_json({"type": "done", "stats": stats})
    finally:
        cancel.set()
        receiver.cancel()
        await asyncio.gather(receiver, worker, return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    engine = A2VEngine(args.device)
    engine.load_reference(args.reference)
    web.run_app(create_app(engine), host="127.0.0.1", port=args.port)
