"""Standalone OpenAI/Ollama-compatible *token simulator* for benchmarks.

It streams fixed text with a configurable time to first token and per-token delay
over real HTTP (SSE / NDJSON). It lets the real streaming, cancellation and
socket-teardown paths be measured when no real LLM is reachable. **It is not a
model.** Run the agent with ``LLM_SIMULATED=true`` so every result is labelled
MOCK.

    python -m benchmarks.fake_llm_server --port 8100 --ttft-ms 120 --token-ms 15
    LLM_PROVIDER=openai_compat LLM_BASE_URL=http://127.0.0.1:8100/v1 LLM_SIMULATED=true python app.py
"""
from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

TEXT = ("Sure. From what I can tell, you are asking about the scene in front of the camera, "
        "and I am happy to walk you through it step by step while you listen.")


def make_app(ttft_ms: float, token_ms: float) -> FastAPI:
    app = FastAPI()
    state = {"disconnects": 0, "requests": 0}

    async def gen(fmt: str):
        try:
            await asyncio.sleep(ttft_ms / 1000)
            for i, w in enumerate(TEXT.split(" ")):
                tok = w if i == 0 else " " + w
                if fmt == "sse":
                    yield "data: " + json.dumps({"choices": [{"delta": {"content": tok}}]}) + "\n\n"
                else:
                    yield json.dumps({"message": {"content": tok}, "done": False}) + "\n"
                await asyncio.sleep(token_ms / 1000)
            yield "data: [DONE]\n\n" if fmt == "sse" else json.dumps({"done": True}) + "\n"
        except asyncio.CancelledError:
            state["disconnects"] += 1
            raise

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "simulator"}]}

    @app.get("/stats")
    async def stats():
        return state

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        state["requests"] += 1
        await request.json()
        return StreamingResponse(gen("sse"), media_type="text/event-stream")

    @app.post("/api/chat")
    async def ollama(request: Request):
        state["requests"] += 1
        await request.json()
        return StreamingResponse(gen("ndjson"), media_type="application/x-ndjson")

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--ttft-ms", type=float, default=120)
    ap.add_argument("--token-ms", type=float, default=15)
    a = ap.parse_args()
    uvicorn.run(make_app(a.ttft_ms, a.token_ms), host="127.0.0.1", port=a.port, log_level="warning")
