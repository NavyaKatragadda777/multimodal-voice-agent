"""Streaming LLM adapters.

Real backends
* ``OpenAICompatLLM`` - any OpenAI-compatible ``/chat/completions`` with
  ``stream=true`` (OpenAI, vLLM, llama.cpp server, LM Studio, Groq, Together, and
  Ollama's ``/v1``). Server-sent events are parsed incrementally.
* ``OllamaLLM``       - Ollama's native ``/api/chat`` NDJSON stream. Images are
  sent in Ollama's ``images`` field, so local vision models (qwen2.5vl, llava,
  gemma3, ...) receive webcam frames directly.

Cancellation: the consumer cancels the asyncio task. httpx closes the response
inside ``async with`` and the server sees the client disconnect, so generation
stops on the server (verified against a real HTTP server in the tests).

``MockLLM`` exists for tests and offline demos. It is always labelled mock and
is **never** substituted for a real model unless ``FALLBACK_TO_MOCK=true``, in
which case every substituted turn is flagged ``fallback`` in metrics and in the UI.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional, Protocol

import httpx

from inference.base import ProviderInfo, is_local_url
from inference.http_utils import (ProviderError, RetryPolicy, make_client, open_stream, probe)

log = logging.getLogger(__name__)


class LLMError(ProviderError):
    pass


def _as_llm_error(exc: Exception, label: str) -> LLMError:
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, ProviderError):
        return LLMError(str(exc), exc.status, exc.retry_after)
    return LLMError(str(_http_error(label, exc)))


class LLMClient(Protocol):
    info: ProviderInfo

    def stream(self, messages: list[dict]) -> AsyncIterator[str]: ...


def _http_error(label: str, exc: Exception) -> LLMError:
    if isinstance(exc, httpx.TimeoutException):
        return LLMError(f"{label}: timeout ({type(exc).__name__})")
    if isinstance(exc, httpx.ConnectError):
        return LLMError(f"{label}: cannot connect ({exc})")
    return LLMError(f"{label}: {exc}")


class OpenAICompatLLM:
    def __init__(self, base_url: str, api_key: str, model: str, max_tokens: int = 160,
                 temperature: float = 0.6, timeout_s: float = 20.0, connect_timeout_s: float = 5.0,
                 vision: bool = False, retry: Optional[RetryPolicy] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.vision = vision
        self.retry = retry or RetryPolicy()
        self.info = ProviderInfo("llm", "openai_compat", model, remote=not is_local_url(self.base_url))
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        # read timeout bounds the wait for *each* streamed chunk, incl. the first token
        self._client = make_client(timeout_s, connect_timeout_s, headers)
        self.stats = {"malformed_lines": 0, "truncated_streams": 0}

    async def warmup(self) -> None:
        """Open the TCP/TLS connection ahead of the first turn (saves a handshake)."""
        await self.health()

    async def health(self) -> dict:
        ok, ms, detail = await probe(self._client, f"{self.base_url}/models")
        return {"ok": ok, "latency_ms": round(ms, 1), "detail": detail}

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        payload = {"model": self.model, "messages": messages, "stream": True,
                   "max_tokens": self.max_tokens, "temperature": self.temperature}
        n_tokens = 0
        done = False
        try:
            async with open_stream(self._client, "POST", f"{self.base_url}/chat/completions",
                                   self.info.label, self.retry, json=payload) as resp:
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        self.stats["malformed_lines"] += 1
                        continue
                    if not isinstance(chunk, dict):
                        self.stats["malformed_lines"] += 1
                        continue
                    if "error" in chunk:
                        raise LLMError(f"{self.info.label}: {chunk['error']}")
                    try:
                        choice = chunk["choices"][0]
                        delta = (choice.get("delta") or {}).get("content")
                    except (KeyError, IndexError, TypeError, AttributeError):
                        self.stats["malformed_lines"] += 1
                        continue
                    if choice.get("finish_reason"):
                        done = True
                    if delta:
                        n_tokens += 1
                        yield delta
        except LLMError:
            raise
        except (ProviderError, httpx.HTTPError, httpx.StreamError) as exc:
            raise _as_llm_error(exc, self.info.label) from exc
        if n_tokens == 0:
            raise LLMError(f"{self.info.label}: empty or malformed stream "
                           f"({self.stats['malformed_lines']} malformed lines, done={done})")
        if not done:
            self.stats["truncated_streams"] += 1
            log.warning("%s: stream ended without [DONE]/finish_reason (truncated)", self.info.label)

    async def aclose(self) -> None:
        await self._client.aclose()


def to_ollama_messages(messages: list[dict]) -> list[dict]:
    """Convert OpenAI-style messages (with image_url parts) to Ollama format."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            text = " ".join(p.get("text", "") for p in c if p.get("type") == "text")
            images = []
            for p in c:
                if p.get("type") == "image_url":
                    url = p["image_url"]["url"]
                    images.append(url.split(",", 1)[1] if url.startswith("data:") else url)
            msg = {"role": m["role"], "content": text}
            if images:
                msg["images"] = images
            out.append(msg)
        else:
            out.append({"role": m["role"], "content": str(c)})
    return out


class OllamaLLM:
    def __init__(self, base_url: str, model: str, max_tokens: int = 160, temperature: float = 0.6,
                 timeout_s: float = 30.0, keep_alive: str = "30m", vision: bool = False,
                 retry: Optional[RetryPolicy] = None, load_options: Optional[dict] = None,
                 prime_system: str = "") -> None:
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.model = model
        # Options that decide how the model is loaded (num_ctx, num_gpu). They must be
        # identical on every request to this model, or Ollama reloads it.
        self.load_options = dict(load_options or {})
        self.prime_system = prime_system
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.keep_alive = keep_alive
        self.vision = vision
        self.retry = retry or RetryPolicy()
        self.info = ProviderInfo("llm", "ollama", model, remote=not is_local_url(self.base_url))
        self._client = make_client(timeout_s)
        self.stats = {"malformed_lines": 0, "truncated_streams": 0}

    async def health(self) -> dict:
        """Server reachable *and* the model is pulled (GET /api/tags)."""
        ok, ms, detail = await probe(self._client, f"{self.base_url}/api/tags")
        if ok:
            try:
                tags = (await self._client.get(f"{self.base_url}/api/tags", timeout=3)).json()
                names = {m.get("name", "") for m in tags.get("models", [])}
                if not any(n == self.model or n.split(":")[0] == self.model for n in names):
                    return {"ok": False, "latency_ms": round(ms, 1),
                            "detail": f"model {self.model!r} not pulled (have: {sorted(names)[:5]})"}
            except Exception as exc:
                return {"ok": False, "latency_ms": round(ms, 1), "detail": f"bad /api/tags: {exc}"}
        return {"ok": ok, "latency_ms": round(ms, 1), "detail": detail}

    async def warmup(self) -> None:
        """Load the model, then evaluate the system prompt once so Ollama keeps it in
        its prompt cache: the first real turn only processes the new tokens."""
        try:
            await self._client.post(f"{self.base_url}/api/chat", json={
                "model": self.model, "messages": [], "keep_alive": self.keep_alive,
                "options": dict(self.load_options)})
            if self.prime_system:
                await self._client.post(f"{self.base_url}/api/chat", json={
                    "model": self.model, "stream": False, "keep_alive": self.keep_alive,
                    "messages": [{"role": "system", "content": self.prime_system},
                                 {"role": "user", "content": 'User said: "Hi."'}],
                    "options": {**self.load_options, "num_predict": 1, "temperature": self.temperature}})
        except Exception as exc:
            log.warning("Ollama warmup failed: %s", exc)

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        payload = {"model": self.model, "messages": to_ollama_messages(messages), "stream": True,
                   "keep_alive": self.keep_alive,
                   "options": {**self.load_options, "num_predict": self.max_tokens,
                               "temperature": self.temperature}}
        n_tokens = 0
        done = False
        try:
            async with open_stream(self._client, "POST", f"{self.base_url}/api/chat",
                                   self.info.label, self.retry, json=payload) as resp:
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        self.stats["malformed_lines"] += 1
                        continue
                    if not isinstance(chunk, dict):
                        self.stats["malformed_lines"] += 1
                        continue
                    if chunk.get("error"):
                        raise LLMError(f"{self.info.label}: {chunk['error']}")
                    delta = (chunk.get("message") or {}).get("content") \
                        if isinstance(chunk.get("message"), dict) else None
                    if delta:
                        n_tokens += 1
                        yield delta
                    if chunk.get("done"):
                        done = True
                        break
        except LLMError:
            raise
        except (ProviderError, httpx.HTTPError, httpx.StreamError) as exc:
            raise _as_llm_error(exc, self.info.label) from exc
        if n_tokens == 0:
            raise LLMError(f"{self.info.label}: empty or malformed stream "
                           f"({self.stats['malformed_lines']} malformed lines, done={done})")
        if not done:
            self.stats["truncated_streams"] += 1
            log.warning("%s: stream ended without done=true (truncated)", self.info.label)

    async def aclose(self) -> None:
        await self._client.aclose()


class MockLLM:
    """Offline stand-in for tests. Output is templated; timing is simulated."""

    def __init__(self, ttft_ms: float = 120.0, token_ms: float = 15.0, reply_words: int = 0) -> None:
        self.ttft_ms = ttft_ms
        self.token_ms = token_ms
        self.reply_words = reply_words  # 0 = full template
        self.info = ProviderInfo("llm", "mock", "template", mock=True)
        self.vision = False
        self.fail_next = False  # test hook

    async def health(self) -> dict:
        return {"ok": True, "latency_ms": 0.0, "detail": "mock (no model)"}

    @staticmethod
    def _compose(messages: list[dict]) -> str:
        user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, list):
                    c = " ".join(p.get("text", "") for p in c if p.get("type") == "text")
                user = str(c)
                break
        heard = user.split("User said:")[-1].strip().strip('"') if "User said:" in user else user
        parts = [f"I heard: {heard[:120] or 'something'}."]
        if "Visual context:" in user:
            seen = user.split("Visual context:")[1].split("\n")[0].strip()
            parts.append(f"The vision system reported: {seen[:140].rstrip('.')}.")
        parts.append("This reply comes from the offline mock language model, so it is a placeholder, "
                     "not a real answer.")
        return " ".join(parts)

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        if self.fail_next:
            self.fail_next = False
            raise LLMError("mock LLM failure (test hook)")
        await asyncio.sleep(self.ttft_ms / 1000)
        words = self._compose(messages).split(" ")
        if self.reply_words:
            words = words[: self.reply_words]
        for i, w in enumerate(words):
            yield (w if i == 0 else " " + w)
            await asyncio.sleep(self.token_ms / 1000)


@dataclass
class FallbackLLM:
    """Primary with an optional fallback used only if the primary fails before
    its first token. ``last_used`` / ``last_fallback`` describe the latest turn."""

    primary: LLMClient
    fallback: Optional[LLMClient] = None
    fallback_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.last_used: ProviderInfo = self.primary.info
        self.last_fallback = False

    @property
    def info(self) -> ProviderInfo:
        return self.primary.info

    @property
    def vision(self) -> bool:
        return bool(getattr(self.primary, "vision", False))

    async def warmup(self) -> None:
        w = getattr(self.primary, "warmup", None)
        if w:
            await w()

    async def health(self) -> dict:
        h = getattr(self.primary, "health", None)
        return await h() if h else {"ok": True, "detail": "no health probe"}

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        started = False
        self.last_used, self.last_fallback = self.primary.info, False
        try:
            async for tok in self.primary.stream(messages):
                started = True
                yield tok
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if started or self.fallback is None:
                raise
            log.warning("LLM %s failed before first token (%s); FALLING BACK to %s",
                        self.primary.info.label, exc, self.fallback.info.label)
            self.fallback_count += 1
        self.last_used, self.last_fallback = self.fallback.info, True
        async for tok in self.fallback.stream(messages):
            yield tok
