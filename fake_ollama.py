"""An Ollama stand-in that reproduces the *scheduling* behaviour that matters here.

Real Ollama serves one loaded model with a fixed number of parallel slots
(``OLLAMA_NUM_PARALLEL``; on an 8 GB Mac with a vision model this is
effectively 1). Requests that arrive while the slot is busy wait in a queue and
receive no bytes until they are scheduled. Prompt evaluation (prefill), including
image encoding, is one forward pass that is not interrupted by the client going
away; generation stops at the next token once the client disconnects.

This server models exactly that, with configurable costs:
* ``slots``             parallel slots per model (default 1)
* ``image_s``           prefill cost per attached image
* ``prefill_s``         prefill cost of the text prompt
* ``token_s``           time per generated token
It records, per request, the queue wait, start, first token and end, and whether
the client disconnected, so tests can attribute latency to queueing.
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from dataclasses import dataclass, field

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

REPLY = "Sure. I can see you clearly and I am happy to help with that question right now."


@dataclass
class Costs:
    image_s: float = 1.0
    prefill_s: float = 0.2
    token_s: float = 0.02
    slots: int = 1


@dataclass
class Rec:
    kind: str  # "chat_stream" | "chat_once"
    images: int
    arrived: float
    started: float = 0.0
    first_token: float = 0.0
    ended: float = 0.0
    disconnected: bool = False

    @property
    def queued_s(self) -> float:
        return self.started - self.arrived


@dataclass
class FakeOllama:
    costs: Costs = field(default_factory=Costs)
    models: tuple[str, ...] = ("qwen2.5vl:3b",)
    capabilities: tuple[str, ...] = ("completion", "vision")
    caps_by_model: dict = field(default_factory=dict)  # per-model override of capabilities

    def __post_init__(self) -> None:
        self.records: list[Rec] = []
        self.bodies: list[dict] = []  # every /api/chat request body, for payload checks
        self._slots: dict[str, asyncio.Semaphore] = {}
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        self.server = uvicorn.Server(uvicorn.Config(self._app(), host="127.0.0.1", port=self.port,
                                                    log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def slot(self, model: str) -> asyncio.Semaphore:
        if model not in self._slots:
            self._slots[model] = asyncio.Semaphore(self.costs.slots)
        return self._slots[model]

    def _app(self) -> FastAPI:
        app = FastAPI()

        @app.get("/api/tags")
        async def tags():
            return {"models": [{"name": m} for m in self.models]}

        @app.get("/api/version")
        async def version():
            return {"version": "fake-0.0"}

        @app.get("/api/ps")
        async def ps():
            return {"models": [{"name": m, "size": 3_000_000_000, "size_vram": 3_000_000_000}
                               for m in self.models]}

        @app.post("/api/show")
        async def show(request: Request):
            name = (await request.json()).get("model", "")
            if name not in self.models:
                return JSONResponse({"error": f"model '{name}' not found"}, status_code=404)
            caps = self.caps_by_model.get(name, self.capabilities)
            return {"capabilities": list(caps), "details": {"family": "fake"}}

        @app.post("/api/generate")
        async def generate():
            return {"done": True}

        @app.post("/api/chat")
        async def chat(request: Request):
            body = await request.json()
            self.bodies.append(body)
            model = body.get("model", "")
            msgs = body.get("messages") or []
            n_img = sum(len(m.get("images") or []) for m in msgs)
            stream = body.get("stream", True)
            rec = Rec("chat_stream" if stream else "chat_once", n_img, time.perf_counter())
            self.records.append(rec)
            if not msgs:  # warm-up / load request
                rec.started = rec.ended = time.perf_counter()
                return {"done": True}
            c = self.costs
            sem = self.slot(model)
            await sem.acquire()  # queue: nothing is sent until scheduled
            released = False

            def release() -> None:
                nonlocal released
                if not released:
                    released = True
                    sem.release()

            try:
                rec.started = time.perf_counter()
                # prefill (incl. image encoding) is one uninterruptible forward pass
                await asyncio.shield(asyncio.sleep(c.prefill_s + n_img * c.image_s))
            except asyncio.CancelledError:
                rec.disconnected = True
                await asyncio.sleep(max(0.0, rec.started + c.prefill_s + n_img * c.image_s
                                        - time.perf_counter()))
                rec.ended = time.perf_counter()
                release()
                raise
            words = REPLY.split(" ")
            if not stream:
                await asyncio.sleep(c.token_s * 12)
                rec.first_token = rec.ended = time.perf_counter()
                release()
                return JSONResponse({"message": {"role": "assistant",
                                                 "content": f"A person at a desk ({n_img} images)."},
                                     "done": True})

            async def gen():
                try:
                    for i, w in enumerate(words):
                        if await request.is_disconnected():
                            rec.disconnected = True
                            return
                        if i == 0:
                            rec.first_token = time.perf_counter()
                        yield json.dumps({"message": {"content": (w if i == 0 else " " + w)},
                                          "done": False}) + "\n"
                        await asyncio.sleep(c.token_s)
                    yield json.dumps({"done": True}) + "\n"
                except asyncio.CancelledError:
                    rec.disconnected = True
                    raise
                finally:
                    rec.ended = time.perf_counter()
                    release()

            return StreamingResponse(gen(), media_type="application/x-ndjson")

        return app

    def __enter__(self) -> "FakeOllama":
        self.thread.start()
        t0 = time.time()
        while not self.server.started:
            if time.time() - t0 > 10:
                raise RuntimeError("fake ollama did not start")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(5)

    def chats(self, kind: str) -> list[Rec]:
        return [r for r in self.records if r.kind == kind and r.started]
