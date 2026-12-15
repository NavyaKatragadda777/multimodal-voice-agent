"""Vision-language adapters. They receive real JPEG webcam frames.

* ``OpenAICompatVLM`` - OpenAI-compatible vision chat (GPT-4o-mini, vLLM serving
  Qwen2.5-VL / LLaVA, llama.cpp server with an mmproj, LM Studio ...).
* ``OllamaVLM``       - Ollama native ``/api/chat`` with base64 ``images``
  (qwen2.5vl, llava, gemma3, minicpm-v, moondream ...).
* ``MockVLM``         - tests only; says explicitly that it does not see.

There is deliberately **no heuristic fallback**. Pixel statistics are not visual
understanding. If no VLM is configured, or the VLM fails, the visual context is
reported as *unavailable* and the LLM is told so.

Two operations:
* ``describe(frames)``      - dense background caption (people count, clothing
                              colours, held objects, visible objects, text).
* ``ask(frames, question)`` - targeted visual question answering.
"""
from __future__ import annotations

import asyncio
import base64
import logging
from typing import Optional, Protocol

import httpx

from inference.base import ProviderInfo, is_local_url
from inference.http_utils import (MalformedResponseError, ProviderError, RetryPolicy, make_client,
                                  probe, request_json)
from vision.frame_filter import KeptFrame

log = logging.getLogger(__name__)

CAPTION_PROMPT = (
    "You are the eyes of a real-time voice assistant looking through a webcam. "
    "Describe the image factually in at most 45 words: how many people are visible; "
    "each person's clothing and colours; what they are holding; notable objects; "
    "any readable text; the setting. No preamble, no speculation."
)
QA_PROMPT = ("You are the eyes of a voice assistant looking through a webcam. Answer the "
             "question about the image in one short factual sentence. If it cannot be "
             "determined from the image, say so. Question: ")


class VLMError(ProviderError):
    pass


class VLMClient(Protocol):
    info: ProviderInfo

    async def describe(self, frames: list[KeptFrame]) -> str: ...

    async def ask(self, frames: list[KeptFrame], question: str) -> str: ...


def frame_b64(f: KeptFrame) -> str:
    return base64.b64encode(f.jpeg).decode()


def frame_to_data_uri(f: KeptFrame) -> str:
    return "data:image/jpeg;base64," + frame_b64(f)


class OpenAICompatVLM:
    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 10.0,
                 detail: str = "low", max_tokens: int = 80) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.detail = detail
        self.max_tokens = max_tokens
        self.info = ProviderInfo("vlm", "openai_compat", model, remote=not is_local_url(self.base_url))
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = make_client(timeout_s, headers=headers)
        self.retry = RetryPolicy()

    async def health(self) -> dict:
        ok, ms, detail = await probe(self._client, f"{self.base_url}/models")
        return {"ok": ok, "latency_ms": round(ms, 1), "detail": detail}

    async def _chat(self, frames: list[KeptFrame], text: str) -> str:
        if not frames:
            raise VLMError("no frames to analyse")
        content: list[dict] = [{"type": "text", "text": text}]
        content += [{"type": "image_url", "image_url": {"url": frame_to_data_uri(f), "detail": self.detail}}
                    for f in frames]
        try:
            data = await request_json(self._client, "POST", f"{self.base_url}/chat/completions",
                                      self.info.label, self.retry, json={
                                          "model": self.model, "max_tokens": self.max_tokens,
                                          "temperature": 0.1,
                                          "messages": [{"role": "user", "content": content}]})
            text_out = data["choices"][0]["message"]["content"]
        except ProviderError as exc:
            raise VLMError(str(exc), exc.status, exc.retry_after) from exc
        except (KeyError, IndexError, TypeError) as exc:
            raise VLMError(f"{self.info.label}: malformed response: missing {exc}") from exc
        except httpx.HTTPError as exc:
            raise VLMError(f"{self.info.label}: {exc}") from exc
        if not isinstance(text_out, str) or not text_out.strip():
            raise VLMError(f"{self.info.label}: empty answer")
        return text_out.strip()

    async def describe(self, frames: list[KeptFrame]) -> str:
        return await self._chat(frames, CAPTION_PROMPT)

    async def ask(self, frames: list[KeptFrame], question: str) -> str:
        return await self._chat(frames, QA_PROMPT + question)

    async def aclose(self) -> None:
        await self._client.aclose()


class OllamaVLM:
    def __init__(self, base_url: str, model: str, timeout_s: float = 20.0,
                 keep_alive: str = "30m", max_tokens: int = 80, load_options: Optional[dict] = None) -> None:
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.model = model
        self.load_options = dict(load_options or {})  # same as the LLM's: no reload between them
        self.keep_alive = keep_alive
        self.max_tokens = max_tokens
        self.info = ProviderInfo("vlm", "ollama", model, remote=not is_local_url(self.base_url))
        self._client = make_client(timeout_s)
        self.retry = RetryPolicy()

    async def health(self) -> dict:
        ok, ms, detail = await probe(self._client, f"{self.base_url}/api/tags")
        return {"ok": ok, "latency_ms": round(ms, 1), "detail": detail}

    async def _chat(self, frames: list[KeptFrame], text: str) -> str:
        if not frames:
            raise VLMError("no frames to analyse")
        try:
            data = await request_json(self._client, "POST", f"{self.base_url}/api/chat",
                                      self.info.label, self.retry, json={
                                          "model": self.model, "stream": False, "keep_alive": self.keep_alive,
                                          "options": {**self.load_options, "num_predict": self.max_tokens,
                                                      "temperature": 0.1},
                                          "messages": [{"role": "user", "content": text,
                                                        "images": [frame_b64(f) for f in frames]}]})
            if data.get("error"):
                raise VLMError(f"{self.info.label}: {data['error']}")
            text_out = data["message"]["content"]
        except VLMError:
            raise
        except ProviderError as exc:
            raise VLMError(str(exc), exc.status, exc.retry_after) from exc
        except (KeyError, TypeError) as exc:
            raise VLMError(f"{self.info.label}: malformed response: missing {exc}") from exc
        except httpx.HTTPError as exc:
            raise VLMError(f"{self.info.label}: {exc}") from exc
        if not isinstance(text_out, str) or not text_out.strip():
            raise VLMError(f"{self.info.label}: empty answer")
        return text_out.strip()

    async def describe(self, frames: list[KeptFrame]) -> str:
        return await self._chat(frames, CAPTION_PROMPT)

    async def ask(self, frames: list[KeptFrame], question: str) -> str:
        return await self._chat(frames, QA_PROMPT + question)

    async def aclose(self) -> None:
        await self._client.aclose()


class MockVLM:
    """Test double. It does not look at pixels and says so."""

    def __init__(self, delay_ms: float = 0.0) -> None:
        self.delay_ms = delay_ms
        self.info = ProviderInfo("vlm", "mock", "no-vision", mock=True)
        self.calls: list[tuple[str, int]] = []

    async def health(self) -> dict:
        return {"ok": True, "latency_ms": 0.0, "detail": "mock (no vision)"}

    async def describe(self, frames: list[KeptFrame]) -> str:
        await asyncio.sleep(self.delay_ms / 1000)
        self.calls.append(("describe", len(frames)))
        return "[mock VLM: no visual understanding]"

    async def ask(self, frames: list[KeptFrame], question: str) -> str:
        await asyncio.sleep(self.delay_ms / 1000)
        self.calls.append(("ask", len(frames)))
        return "[mock VLM: cannot answer visual questions]"
