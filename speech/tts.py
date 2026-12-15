"""Streaming text-to-speech adapters. All yield mono PCM16LE bytes.

* ``OpenAITTS``  - OpenAI-compatible ``/audio/speech`` with ``response_format=pcm``
  streamed over HTTP (24 kHz). First bytes arrive before synthesis completes.
* ``EspeakTTS``  - real local synthesis with the espeak-ng binary, run as an
  asyncio subprocess and read incrementally from stdout (22.05 kHz). Robotic
  voice, but genuinely offline and fast.
* ``SherpaPiperTTS`` - local neural TTS (Piper/VITS voices) via sherpa-onnx; models
  from the official k2-fsa GitHub releases. Synthesis runs in a worker thread; audio
  is handed to the event loop sentence by sentence, and cancellation stops the
  thread at the next callback.
* ``MockTTS``    - synthetic tone "babble" with simulated latency, for tests.
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import struct
import threading
from pathlib import Path
from typing import AsyncIterator, Optional, Protocol

import httpx
import numpy as np

from inference.base import ProviderInfo
from inference.http_utils import ProviderError, RetryPolicy, make_client, open_stream, probe

log = logging.getLogger(__name__)


class TTSClient(Protocol):
    info: ProviderInfo
    sample_rate: int

    def stream(self, text: str) -> AsyncIterator[bytes]: ...


class TTSError(ProviderError):
    pass


class OpenAITTS:
    sample_rate = 24000

    def __init__(self, base_url: str, api_key: str, model: str, voice: str,
                 timeout_s: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model, self.voice = model, voice
        self.info = ProviderInfo("tts", "openai", model, remote=True)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = make_client(timeout_s, headers=headers)
        self.retry = RetryPolicy()

    async def health(self) -> dict:
        ok, ms, detail = await probe(self._client, f"{self.base_url}/models")
        return {"ok": ok, "latency_ms": round(ms, 1), "detail": detail}

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        payload = {"model": self.model, "voice": self.voice, "input": text, "response_format": "pcm"}
        carry = b""
        try:
            async with open_stream(self._client, "POST", f"{self.base_url}/audio/speech",
                                   self.info.label, self.retry, json=payload) as r:
                ctype = r.headers.get("content-type", "")
                if "json" in ctype or "text/" in ctype:  # an error body with HTTP 200
                    raise TTSError(f"{self.info.label}: expected PCM audio, got {ctype}: "
                                   f"{(await r.aread())[:120]!r}")
                async for chunk in r.aiter_bytes(2048):
                    data = carry + chunk
                    cut = len(data) // 2 * 2  # keep PCM16 sample alignment across chunks
                    carry = data[cut:]
                    if cut:
                        yield data[:cut]
        except TTSError:
            raise
        except ProviderError as exc:
            raise TTSError(str(exc), exc.status, exc.retry_after) from exc
        except httpx.TimeoutException as exc:
            raise TTSError(f"{self.info.label}: timeout") from exc
        except httpx.HTTPError as exc:
            raise TTSError(f"{self.info.label}: {exc}") from exc

    async def aclose(self) -> None:
        await self._client.aclose()


class SherpaPiperTTS:
    """Piper (VITS) neural voice through sherpa-onnx."""

    def __init__(self, model_dir: str, num_threads: int = 2, speed: float = 1.0,
                 speaker_id: int = 0, provider: str = "cpu") -> None:
        import sherpa_onnx as so

        from speech.model_files import resolve_model_dir

        d = resolve_model_dir(model_dir, "piper")
        onnx = sorted(d.glob("*.onnx"))
        vits = so.OfflineTtsVitsModelConfig(model=str(onnx[0]), tokens=str(d / "tokens.txt"),
                                            data_dir=str(d / "espeak-ng-data"))
        cfg = so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(vits=vits, num_threads=num_threads,
                                                                  provider=provider),
                                  max_num_sentences=1)
        if not cfg.validate():
            raise ValueError(f"invalid sherpa-onnx TTS config for {model_dir}")
        self._tts = so.OfflineTts(cfg)
        self.sample_rate = self._tts.sample_rate
        self.speed, self.sid = speed, speaker_id
        self._lock = threading.Lock()  # one synthesis at a time per voice instance
        self.info = ProviderInfo("tts", "sherpa_piper", f"{onnx[0].stem}/{provider}")

    def warmup(self) -> None:
        with self._lock:
            self._tts.generate("Hello.", sid=self.sid, speed=self.speed)

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        DONE = object()

        def cb(samples, progress) -> int:
            if stop.is_set():
                return 0  # tells sherpa-onnx to stop generating
            pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1, 1) * 32767).astype("<i2").tobytes()
            loop.call_soon_threadsafe(q.put_nowait, pcm)
            return 1

        def run() -> None:
            try:
                with self._lock:
                    if not stop.is_set():
                        self._tts.generate(text, sid=self.sid, speed=self.speed, callback=cb)
            except Exception as exc:  # surface errors to the consumer
                loop.call_soon_threadsafe(q.put_nowait, TTSError(f"{self.info.label}: {exc}"))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, DONE)

        fut = loop.run_in_executor(None, run)
        try:
            while True:
                item = await q.get()
                if item is DONE:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()  # cancellation or early exit: stop synthesis at the next callback
            if not fut.done():
                fut.add_done_callback(lambda f: f.exception())


class EspeakTTS:
    sample_rate = 22050

    def __init__(self, voice: str = "en-us", speed_wpm: int = 175, binary: Optional[str] = None) -> None:
        self.binary = binary or shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.binary:
            raise FileNotFoundError("espeak-ng not installed")
        self.voice, self.speed = voice, speed_wpm
        self.info = ProviderInfo("tts", "espeak", f"espeak-ng/{voice}")

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        proc = await asyncio.create_subprocess_exec(
            self.binary, "--stdout", "-v", self.voice, "-s", str(self.speed),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL)
        try:
            assert proc.stdin and proc.stdout
            proc.stdin.write(text.encode("utf-8", "ignore") + b"\n")
            await proc.stdin.drain()
            proc.stdin.close()
            header = b""
            while b"data" not in header or len(header) < header.find(b"data") + 8:
                more = await proc.stdout.read(256)
                if not more:
                    return
                header += more
            i = header.find(b"data")
            fmt = header.find(b"fmt ")
            if fmt >= 0:
                self.sample_rate = struct.unpack("<I", header[fmt + 12: fmt + 16])[0]
            rest = header[i + 8:]
            if rest:
                yield rest
            while True:
                chunk = await proc.stdout.read(4096)
                if not chunk:
                    break
                yield chunk
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()


class MockTTS:
    """Synthetic placeholder audio; NOT speech and NOT real TTS latency."""

    def __init__(self, sample_rate: int = 24000, first_chunk_ms: float = 60.0,
                 speedup: float = 4.0, chunk_ms: int = 40) -> None:
        self.sample_rate = sample_rate
        self.first_chunk_ms = first_chunk_ms
        self.speedup = speedup
        self.chunk_ms = chunk_ms
        self.info = ProviderInfo("tts", "mock", "tone-babble", mock=True)
        self.fail_next = False

    def synth(self, text: str) -> np.ndarray:
        sr = self.sample_rate
        out: list[np.ndarray] = []
        for k, word in enumerate(text.split()):
            dur = 0.09 + 0.045 * min(len(word), 10)
            t = np.arange(int(sr * dur)) / sr
            f0 = 130 + 25 * np.sin(2 * np.pi * (k % 5) / 5)
            wave = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in (1, 2, 3, 4))
            env = np.sin(np.pi * t / dur) ** 0.6
            out.append(0.18 * wave * env)
            out.append(np.zeros(int(sr * 0.05)))
        if not out:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(out).astype(np.float32)

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        if self.fail_next:
            self.fail_next = False
            raise TTSError("mock TTS failure (test hook)")
        await asyncio.sleep(self.first_chunk_ms / 1000)
        pcm = (self.synth(text) * 32767).astype("<i2").tobytes()
        step = int(self.sample_rate * self.chunk_ms / 1000) * 2
        for i in range(0, len(pcm), step):
            yield pcm[i:i + step]
            await asyncio.sleep(self.chunk_ms / 1000 / self.speedup)


class FallbackTTS:
    """Primary with an optional fallback (used only before the first byte).
    ``last_fallback`` marks a substituted phrase so the UI/metrics can flag it."""

    def __init__(self, primary: TTSClient, fallback: Optional[TTSClient]) -> None:
        self.primary, self.fallback = primary, fallback
        self.info = primary.info
        self.active: TTSClient = primary
        self.last_fallback = False
        self.fallback_count = 0

    @property
    def sample_rate(self) -> int:
        return self.active.sample_rate

    def warmup(self) -> None:
        w = getattr(self.primary, "warmup", None)
        if w:
            w()

    async def health(self) -> dict:
        h = getattr(self.primary, "health", None)
        if h:
            return await h()
        import time as _t
        t0 = _t.perf_counter()
        try:  # local engines: synthesize one short word end to end
            n = 0
            async for b in self.primary.stream("Hi."):
                n += len(b)
            return {"ok": n > 0, "latency_ms": round((_t.perf_counter() - t0) * 1000, 1),
                    "detail": f"{n} bytes synthesized"}
        except Exception as exc:
            return {"ok": False, "latency_ms": round((_t.perf_counter() - t0) * 1000, 1), "detail": str(exc)[:160]}

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        started = False
        self.active, self.last_fallback = self.primary, False
        try:
            async for b in self.primary.stream(text):
                started = True
                yield b
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if started or self.fallback is None:
                raise
            self.fallback_count += 1
            log.warning("TTS %s failed (%s); FALLING BACK to %s", self.primary.info.label, exc,
                        self.fallback.info.label)
        self.active, self.last_fallback = self.fallback, True
        async for b in self.fallback.stream(text):
            yield b


class CachedTTS:
    """Caches the PCM of short phrases (≤ ``max_words``), such as reply openers
    ("Sure.", "Okay, let me see."), so a repeat costs no synthesis time. The audio
    is identical to a fresh synthesis (deterministic voices). Bounded LRU."""

    def __init__(self, inner, max_words: int = 4, max_entries: int = 128) -> None:
        from collections import OrderedDict
        self.inner = inner
        self.max_words = max_words
        self.max_entries = max_entries
        self._cache: "OrderedDict[tuple[str, int], bytes]" = OrderedDict()
        self.hits = self.misses = 0

    def __getattr__(self, name):  # info, active, last_fallback, warmup, health, primary ...
        return getattr(self.inner, name)

    @property
    def sample_rate(self) -> int:
        return self.inner.sample_rate

    @staticmethod
    def _key(text: str) -> str:
        return " ".join(text.lower().split())

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        key = (self._key(text), self.inner.sample_rate)
        if len(text.split()) > self.max_words:
            async for b in self.inner.stream(text):
                yield b
            return
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            yield self._cache[key]
            return
        self.misses += 1
        parts: list[bytes] = []
        async for b in self.inner.stream(text):
            parts.append(b)
            yield b
        if parts and not getattr(self.inner, "last_fallback", False):  # never cache fallback audio
            self._cache[(key[0], self.inner.sample_rate)] = b"".join(parts)
            if len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)
