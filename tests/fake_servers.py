"""A real HTTP server (uvicorn on a free port) that imitates the OpenAI and Ollama
APIs closely enough to exercise the adapters end to end: SSE / NDJSON streaming,
timeouts, HTTP errors, client disconnects, image payloads and audio payloads.

Behaviour is selected through the ``model`` field:
  ok | slow (200 ms between tokens) | hang (never answers) | error500 | midfail (error after 2 tokens)
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import threading
import time
import wave

import uvicorn
from fastapi import FastAPI, Request, UploadFile, Form
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image

TOKENS = ["Hello", " there", ",", " I", " can", " help", " with", " that", "."]


class Recorder:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.disconnects: list[float] = []
        self.images: list[tuple[int, int]] = []
        self.calls: dict[str, int] = {}

    def hit(self, key: str) -> int:
        self.calls[key] = self.calls.get(key, 0) + 1
        return self.calls[key]


def decode_images(b64s: list[str], rec: Recorder) -> list[tuple[int, int]]:
    sizes = []
    for b in b64s:
        img = Image.open(io.BytesIO(base64.b64decode(b)))
        assert img.format == "JPEG"
        sizes.append(img.size)
    rec.images += sizes
    return sizes


def make_app(rec: Recorder) -> FastAPI:
    app = FastAPI()

    async def token_stream(model: str, fmt: str, request: Request):
        delay = 0.2 if model == "slow" else 0.01
        if model == "malformed":
            yield "data: {not json\n\n" if fmt == "sse" else "{oops\n"
            yield "data: [1, 2]\n\n" if fmt == "sse" else "[1,2]\n"
            yield "data: [DONE]\n\n" if fmt == "sse" else json.dumps({"done": True}) + "\n"
            return
        if model == "truncated":
            for tok in TOKENS[:3]:
                yield ("data: " + json.dumps({"choices": [{"delta": {"content": tok}}]}) + "\n\n") if fmt == "sse" \
                    else json.dumps({"message": {"content": tok}, "done": False}) + "\n"
            return
        try:
            for i, tok in enumerate(TOKENS * (6 if model == "slow" else 1)):
                if model == "midfail" and i == 2:
                    if fmt == "sse":
                        yield f"data: {json.dumps({'error': 'model crashed'})}\n\n"
                    else:
                        yield json.dumps({"error": "model crashed"}) + "\n"
                    return
                await asyncio.sleep(delay)
                if fmt == "sse":
                    yield "data: " + json.dumps({"choices": [{"delta": {"content": tok}}]}) + "\n\n"
                else:
                    yield json.dumps({"message": {"role": "assistant", "content": tok}, "done": False}) + "\n"
            yield "data: [DONE]\n\n" if fmt == "sse" else json.dumps({"done": True}) + "\n"
        except asyncio.CancelledError:  # client went away mid-stream
            rec.disconnects.append(time.perf_counter())
            raise

    def images_from_openai(messages: list[dict]) -> list[str]:
        out = []
        for m in messages:
            if isinstance(m.get("content"), list):
                for p in m["content"]:
                    if p.get("type") == "image_url":
                        out.append(p["image_url"]["url"].split(",", 1)[1])
        return out

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "ok"}]}

    @app.get("/api/tags")
    async def tags():
        return {"models": [{"name": "ok:latest"}, {"name": "llava:7b"}]}

    def rate_limited(model: str):
        if model == "ratelimit_always" or (model == "ratelimit_once" and rec.hit(model) == 1):
            return JSONResponse({"error": "slow down"}, status_code=429, headers={"Retry-After": "0.1"})
        if model == "busy_once" and rec.hit(model) == 1:
            return JSONResponse({"error": "overloaded"}, status_code=503)
        return None

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        rec.requests.append({"path": "chat", "body": body})
        model = body.get("model", "ok")
        if model == "hang":
            await asyncio.sleep(60)
        if model == "error500":
            return JSONResponse({"error": "boom"}, status_code=500)
        if (rl := rate_limited(model)) is not None:
            return rl
        if model == "vlm_malformed" and not body.get("stream"):
            return {"choices": []}
        if model == "vlm_notjson" and not body.get("stream"):
            from fastapi.responses import PlainTextResponse
            return PlainTextResponse("<html>gateway</html>")
        imgs = images_from_openai(body["messages"])
        if not body.get("stream"):
            sizes = decode_images(imgs, rec)
            text = body["messages"][-1]["content"][0]["text"]
            return {"choices": [{"message": {"content": f"saw {len(sizes)} jpeg images {sizes}; prompt=...{text[-60:]}"}}]}
        decode_images(imgs, rec)
        return StreamingResponse(token_stream(model, "sse", request), media_type="text/event-stream")

    @app.post("/api/chat")
    async def ollama_chat(request: Request):
        body = await request.json()
        rec.requests.append({"path": "ollama", "body": body})
        model = body.get("model", "ok")
        if model == "error500":
            return JSONResponse({"error": "boom"}, status_code=500)
        if (rl := rate_limited(model)) is not None:
            return rl
        imgs = [b for m in body.get("messages", []) for b in m.get("images", [])]
        sizes = decode_images(imgs, rec)
        if not body.get("stream", True):
            return {"message": {"role": "assistant",
                                "content": f"saw {len(sizes)} jpeg images; prompt=...{body['messages'][-1]['content'][-60:]}"},
                    "done": True}
        return StreamingResponse(token_stream(model, "ndjson", request), media_type="application/x-ndjson")

    @app.post("/v1/audio/transcriptions")
    async def transcribe(file: UploadFile, model: str = Form(...), language: str = Form("en")):
        data = await file.read()
        with wave.open(io.BytesIO(data)) as w:
            info = (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes())
        rec.requests.append({"path": "asr", "model": model, "wav": info})
        if model == "hang":
            await asyncio.sleep(60)
        if model == "asr_malformed":
            return {"transcript": "wrong field"}
        return {"text": f"sr={info[0]} ch={info[1]} width={info[2]} seconds={info[3] / info[0]:.2f}"}

    @app.post("/v1/audio/speech")
    async def speech(request: Request):
        body = await request.json()
        rec.requests.append({"path": "tts", "body": body})
        if body.get("model") == "error500":
            return JSONResponse({"error": "boom"}, status_code=500)
        if body.get("model") == "json200":
            return JSONResponse({"error": "quota exceeded"}, status_code=200)
        if (rl := rate_limited(body.get("model", ""))) is not None:
            return rl

        async def gen():
            pcm = b"\x01\x00" * 24000  # 1 s of PCM16
            for i in range(0, len(pcm), 1001):  # odd-sized chunks on purpose
                await asyncio.sleep(0.001)
                yield pcm[i:i + 1001]
        return StreamingResponse(gen(), media_type="application/octet-stream")

    return app


class FakeServer:
    def __init__(self) -> None:
        self.rec = Recorder()
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        cfg = uvicorn.Config(make_app(self.rec), host="127.0.0.1", port=self.port, log_level="warning")
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "FakeServer":
        self.thread.start()
        t0 = time.time()
        while not self.server.started:
            if time.time() - t0 > 10:
                raise RuntimeError("fake server did not start")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(5)
