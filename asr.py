"""Speech recognition adapters.

Real backends
* ``FasterWhisperASR``   - CTranslate2 Whisper. float16 on CUDA, int8 on CPU; the
                           compute type is validated against what the device supports.
* ``SherpaOfflineASR``   - sherpa-onnx offline models (Moonshine, Whisper) run on
                           ONNX Runtime. Models come from the official k2-fsa GitHub
                           releases (``scripts/download_models.py``), no Hugging Face.
* ``SherpaStreamingASR`` - sherpa-onnx streaming Zipformer transducer. Audio is fed
                           while the user speaks, so the transcript is ready ~10 ms
                           after the last chunk.
* ``OpenAIASR``          - any OpenAI-compatible ``/audio/transcriptions`` endpoint.

Test-only backend
* ``MockASR``            - scripted text or an explicit placeholder; always labelled mock.

All blocking inference runs in worker threads. Inputs are validated (dtype,
NaN/Inf, clipping, minimum length) before reaching a model.
"""
from __future__ import annotations

import asyncio
import io
import logging
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol

import httpx
import numpy as np

from inference.base import ProviderInfo
from inference.http_utils import ProviderError, RetryPolicy, make_client, probe, request_json

log = logging.getLogger(__name__)
SR = 16000
MIN_SAMPLES = int(0.1 * SR)


class ASRError(ProviderError):
    """Raised when transcription fails; carries the provider label."""


@dataclass
class ASRResult:
    text: str
    ms: float
    provider: ProviderInfo
    fallback: bool = False  # True if a fallback (possibly mock) produced this text


class ASRClient(Protocol):
    info: ProviderInfo

    async def transcribe(self, audio: np.ndarray) -> ASRResult: ...


def prepare_audio(audio: np.ndarray) -> np.ndarray:
    """Validate and normalise model input: float32 mono [-1, 1], finite."""
    a = np.asarray(audio)
    if a.ndim > 1:
        a = a.mean(axis=1 if a.shape[1] < a.shape[0] else 0)
    if a.dtype == np.int16:
        a = a.astype(np.float32) / 32768.0
    a = a.astype(np.float32, copy=False)
    if not np.all(np.isfinite(a)):
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(a, -1.0, 1.0)


def pcm_to_wav(audio: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((prepare_audio(audio) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------- faster-whisper
def whisper_compute_type(device: str, requested: str = "auto") -> str:
    """Pick a compute type the device actually supports (never assume CUDA features)."""
    preferred = {"cuda": ["float16", "int8_float16", "int8", "float32"],
                 "cpu": ["int8", "int8_float32", "float32"]}[device]
    if requested != "auto":
        preferred = [requested] + preferred
    try:
        import ctranslate2
        supported = set(ctranslate2.get_supported_compute_types(device))
        for ct in preferred:
            if ct in supported:
                return ct
    except Exception:  # pragma: no cover - ctranslate2 missing
        pass
    return preferred[0]


class FasterWhisperASR:
    def __init__(self, model: str = "base.en", device: str = "cpu", compute_type: str = "auto",
                 cpu_threads: int = 0, language: str = "en") -> None:
        from faster_whisper import WhisperModel  # optional dependency

        ct = whisper_compute_type(device, compute_type)
        self._model = WhisperModel(model, device=device, compute_type=ct, cpu_threads=cpu_threads)
        self._lock = asyncio.Lock()
        self.language = language
        self.info = ProviderInfo("asr", "faster_whisper", f"{model}/{device}/{ct}")

    def _run(self, audio: np.ndarray) -> str:
        segments, _ = self._model.transcribe(
            audio, beam_size=1, language=self.language, vad_filter=False,
            condition_on_previous_text=False, without_timestamps=True)
        return " ".join(s.text.strip() for s in segments).strip()

    async def warmup(self) -> None:
        await asyncio.to_thread(self._run, np.zeros(SR, dtype=np.float32))

    async def transcribe(self, audio: np.ndarray) -> ASRResult:
        a = prepare_audio(audio)
        t0 = time.perf_counter()
        if len(a) < MIN_SAMPLES:
            return ASRResult("", 0.0, self.info)
        try:
            async with self._lock:
                text = await asyncio.to_thread(self._run, a)
        except Exception as exc:
            raise ASRError(f"{self.info.label}: {exc}") from exc
        return ASRResult(text, (time.perf_counter() - t0) * 1000, self.info)


# ------------------------------------------------------------------ sherpa-onnx
def _first(d: Path, *patterns: str) -> str:
    for p in patterns:
        hits = sorted(d.glob(p))
        if hits:
            return str(hits[0])
    raise FileNotFoundError(f"no file matching {patterns} in {d}")


class SherpaOfflineASR:
    """Moonshine or Whisper via sherpa-onnx (CPU or CUDA ONNX Runtime provider)."""

    def __init__(self, model_dir: str, kind: str = "moonshine", num_threads: int = 2,
                 provider: str = "cpu") -> None:
        import sherpa_onnx as so

        from speech.model_files import resolve_model_dir

        d = resolve_model_dir(model_dir, kind)
        if kind == "moonshine":
            self._rec = so.OfflineRecognizer.from_moonshine(
                preprocessor=_first(d, "preprocess.onnx"),
                encoder=_first(d, "encode.int8.onnx", "encode.onnx"),
                uncached_decoder=_first(d, "uncached_decode.int8.onnx", "uncached_decode.onnx"),
                cached_decoder=_first(d, "cached_decode.int8.onnx", "cached_decode.onnx"),
                tokens=_first(d, "tokens.txt"), num_threads=num_threads, provider=provider)
        elif kind == "whisper":
            self._rec = so.OfflineRecognizer.from_whisper(
                encoder=_first(d, "*encoder.int8.onnx", "*encoder.onnx"),
                decoder=_first(d, "*decoder.int8.onnx", "*decoder.onnx"),
                tokens=_first(d, "*tokens.txt"), language="en", task="transcribe",
                num_threads=num_threads, provider=provider)
        else:
            raise ValueError(f"unknown sherpa offline model kind {kind!r}")
        self._lock = asyncio.Lock()
        self.info = ProviderInfo("asr", f"sherpa_{kind}", f"{d.name}/{provider}")

    # -60 dBFS noise floor: exact digital zeros made Moonshine return "" in testing
    TAIL_PAD = (np.random.default_rng(0).standard_normal(int(0.3 * SR)) * 1e-3).astype(np.float32)

    def _run(self, audio: np.ndarray) -> str:
        # Moonshine can return "" when audio stops right at the last word (found when
        # testing segment-cached decoding); 300 ms of trailing near-silence fixes it.
        s = self._rec.create_stream()
        s.accept_waveform(SR, np.concatenate([audio, self.TAIL_PAD]))
        self._rec.decode_stream(s)
        return s.result.text.strip()

    async def warmup(self) -> None:
        await asyncio.to_thread(self._run, np.zeros(SR // 2, dtype=np.float32))

    async def transcribe(self, audio: np.ndarray) -> ASRResult:
        a = prepare_audio(audio)
        t0 = time.perf_counter()
        if len(a) < MIN_SAMPLES:
            return ASRResult("", 0.0, self.info)
        try:
            async with self._lock:
                text = await asyncio.to_thread(self._run, a)
        except Exception as exc:
            raise ASRError(f"{self.info.label}: {exc}") from exc
        return ASRResult(text, (time.perf_counter() - t0) * 1000, self.info)


@dataclass
class StreamingSession:
    """One live utterance on a streaming recognizer."""

    owner: "SherpaStreamingASR"
    stream: object
    fed: int = 0
    compute_s: float = 0.0
    last_partial: str = ""

    def accept(self, samples: np.ndarray) -> Optional[str]:
        """Feed audio (call from the event loop; ~1 ms per 32 ms chunk). Returns a new partial."""
        t0 = time.perf_counter()
        rec = self.owner._rec
        self.stream.accept_waveform(SR, prepare_audio(samples))
        while rec.is_ready(self.stream):
            rec.decode_stream(self.stream)
        self.fed += len(samples)
        self.compute_s += time.perf_counter() - t0
        text = rec.get_result(self.stream).strip()
        if text != self.last_partial:
            self.last_partial = text
            return text
        return None

    def finalize(self) -> str:
        rec = self.owner._rec
        self.stream.accept_waveform(SR, np.zeros(int(0.3 * SR), dtype=np.float32))  # tail padding
        self.stream.input_finished()
        while rec.is_ready(self.stream):
            rec.decode_stream(self.stream)
        return rec.get_result(self.stream).strip()


class SherpaStreamingASR:
    streaming = True

    def __init__(self, model_dir: str, num_threads: int = 1, provider: str = "cpu") -> None:
        import sherpa_onnx as so

        from speech.model_files import resolve_model_dir

        d = resolve_model_dir(model_dir, "streaming")
        self._rec = so.OnlineRecognizer.from_transducer(
            tokens=_first(d, "tokens.txt"),
            encoder=_first(d, "encoder*.int8.onnx", "encoder*.onnx"),
            decoder=_first(d, "decoder*.int8.onnx", "decoder*.onnx"),
            joiner=_first(d, "joiner*.int8.onnx", "joiner*.onnx"),
            num_threads=num_threads, sample_rate=SR, decoding_method="greedy_search",
            provider=provider)
        self.info = ProviderInfo("asr", "sherpa_streaming", f"{d.name}/{provider}")

    def start(self) -> StreamingSession:
        return StreamingSession(self, self._rec.create_stream())

    async def transcribe(self, audio: np.ndarray) -> ASRResult:
        """Non-streaming convenience path (whole utterance at once)."""
        t0 = time.perf_counter()
        try:
            sess = self.start()
            text = await asyncio.to_thread(lambda: (sess.accept(audio), sess.finalize())[1])
        except Exception as exc:
            raise ASRError(f"{self.info.label}: {exc}") from exc
        return ASRResult(text, (time.perf_counter() - t0) * 1000, self.info)


# ----------------------------------------------------------------- hosted API
class OpenAIASR:
    def __init__(self, base_url: str, api_key: str, model: str = "whisper-1",
                 timeout_s: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.info = ProviderInfo("asr", "openai", model, remote=True)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = make_client(timeout_s, headers=headers)
        self.retry = RetryPolicy()

    async def health(self) -> dict:
        ok, ms, detail = await probe(self._client, f"{self.base_url}/models")
        return {"ok": ok, "latency_ms": round(ms, 1), "detail": detail}

    async def transcribe(self, audio: np.ndarray) -> ASRResult:
        t0 = time.perf_counter()
        a = prepare_audio(audio)
        if len(a) < MIN_SAMPLES:
            return ASRResult("", 0.0, self.info)
        files = {"file": ("utterance.wav", pcm_to_wav(a), "audio/wav")}
        try:
            data = await request_json(self._client, "POST", f"{self.base_url}/audio/transcriptions",
                                      self.info.label, self.retry,
                                      data={"model": self.model, "language": "en",
                                            "response_format": "json"}, files=files)
        except ProviderError as exc:
            raise ASRError(str(exc), exc.status, exc.retry_after) from exc
        except httpx.HTTPError as exc:
            raise ASRError(f"{self.info.label}: {exc}") from exc
        if not isinstance(data.get("text"), str):
            raise ASRError(f"{self.info.label}: malformed response (no 'text'): {str(data)[:120]}")
        text = data["text"].strip()
        return ASRResult(text, (time.perf_counter() - t0) * 1000, self.info)

    async def aclose(self) -> None:
        await self._client.aclose()


# ------------------------------------------------------------------ test mock
class MockASR:
    """No speech recognition happens here. Returns scripted lines (tests and
    benchmarks) or an explicit placeholder describing the utterance length."""

    def __init__(self, delay_ms: float = 40.0) -> None:
        self.delay_ms = delay_ms
        self.script: deque[str] = deque()
        self.info = ProviderInfo("asr", "mock", "placeholder", mock=True)

    async def transcribe(self, audio: np.ndarray) -> ASRResult:
        t0 = time.perf_counter()
        await asyncio.sleep(self.delay_ms / 1000)
        text = self.script.popleft() if self.script else \
            f"[mock transcript: {len(audio) / SR:.1f} s of speech; no ASR model configured]"
        return ASRResult(text, (time.perf_counter() - t0) * 1000, self.info)


async def local_health(obj) -> dict:
    """Local models: a tiny real inference proves the model is loaded and working."""
    t0 = time.perf_counter()
    try:
        await obj.transcribe(np.zeros(int(0.5 * SR), dtype=np.float32) + 1e-3)
        return {"ok": True, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "detail": "inference ok"}
    except Exception as exc:
        return {"ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "detail": str(exc)[:160]}


@dataclass
class FallbackASR:
    """Primary with an optional fallback. The result always names the provider
    that actually produced it, and ``fallback=True`` marks substitutions."""

    primary: ASRClient
    fallback: Optional[ASRClient] = None
    fallback_count: int = field(default=0, init=False)

    @property
    def info(self) -> ProviderInfo:
        return self.primary.info

    @property
    def streaming(self) -> bool:
        return getattr(self.primary, "streaming", False)

    def start(self):
        return self.primary.start()  # type: ignore[attr-defined]

    async def health(self) -> dict:
        h = getattr(self.primary, "health", None)
        return await h() if h else await local_health(self.primary)

    async def transcribe(self, audio: np.ndarray) -> ASRResult:
        try:
            return await self.primary.transcribe(audio)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.fallback is None:
                raise
            self.fallback_count += 1
            log.warning("ASR %s failed (%s); using fallback %s", self.primary.info.label, exc,
                        self.fallback.info.label)
            r = await self.fallback.transcribe(audio)
            r.fallback = True
            return r
