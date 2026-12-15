"""Provider factory.

Selection policy
1. A real backend is chosen when configured or installed (see ``auto`` order below).
2. A mock is chosen **at startup** only if no real backend exists and
   ``ALLOW_MOCK=true``. It is labelled ``[MOCK]`` everywhere: UI banner, provider
   table, every metrics row.
3. A real backend that **fails at runtime** is *not* replaced by a mock unless
   ``FALLBACK_TO_MOCK=true``. If it is, the turn is flagged ``fallback`` in metrics
   and in the UI. Otherwise the user sees an error.
4. There is no substitute for a VLM: without one, visual understanding is
   reported as unavailable.

``auto`` order
* ASR: CUDA → faster-whisper, sherpa Moonshine; CPU → sherpa Moonshine, faster-whisper;
  then OpenAI-compatible API (if a key is set); then mock.
* LLM: Ollama (URL on :11434 or host 'ollama'), else OpenAI-compatible (key or local URL); then mock.
* VLM: same endpoint family as the LLM when configured; otherwise none.
* TTS: OpenAI-compatible (key) → Piper (model present) → espeak-ng → mock.
"""
from __future__ import annotations

import asyncio

import httpx
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from config import ENV_FILE, ENV_FILE_LOADED, Settings, resolve_device
from inference.base import is_local_url
from inference.llm_client import FallbackLLM, MockLLM, OllamaLLM, OpenAICompatLLM
from inference.vlm_client import MockVLM, OllamaVLM, OpenAICompatVLM
from speech.asr import (FallbackASR, FasterWhisperASR, MockASR, OpenAIASR, SherpaOfflineASR,
                        SherpaStreamingASR)
from speech.tts import CachedTTS, EspeakTTS, FallbackTTS, MockTTS, OpenAITTS, SherpaPiperTTS

log = logging.getLogger(__name__)


@dataclass
class Providers:
    asr: Optional[FallbackASR]
    llm: Optional[FallbackLLM]
    vlm: Optional[object]
    tts: object  # CachedTTS(FallbackTTS) or FallbackTTS
    device: str
    mock_asr: MockASR
    mock_llm: MockLLM
    mock_tts: MockTTS
    notes: list[str] = field(default_factory=list)
    # True when the VLM and the LLM are served by the same inference server, so background
    # captions compete with the conversation for the same slot (see VisualContextManager).
    vlm_shared_with_llm: bool = False
    # per stage: what was configured, what actually runs, and why they differ
    selection: dict = field(default_factory=dict)
    vision_llm: Optional[Any] = None  # optional separate model for visual turns

    @property
    def vision_via(self) -> Optional[str]:
        """Which real model can see camera frames: the VLM, or a vision-capable LLM."""
        if self.vision_llm is not None and not self.vision_llm.info.mock:
            return "vision_llm"
        if self.vlm is not None and not getattr(self.vlm, "info").mock:
            return "vlm"
        if self.llm is not None and getattr(self.llm, "vision", False) and not self.llm.info.mock:
            return "llm"
        return None

    @property
    def vision_available(self) -> bool:
        return self.vision_via is not None

    def describe(self) -> dict:
        def info(p: object) -> Optional[dict]:
            return None if p is None else getattr(p, "info").as_dict()
        return {"run_mode": getattr(self, "run_mode", "auto"),
                "asr": info(self.asr), "llm": info(self.llm), "vlm": info(self.vlm),
                "tts": info(self.tts), "device": self.device, "vision_llm": info(self.vision_llm),
                "vision_available": self.vision_available,
                "vision_via": self.vision_via,
                "vlm_shared_with_llm": self.vlm_shared_with_llm,
                "selection": self.selection,
                "notes": self.notes}

    async def health(self, timeout_s: float = 5.0) -> dict:
        """Probe every provider concurrently (bounded); never raises."""
        async def one(kind: str, obj) -> tuple[str, dict]:
            if obj is None:
                return kind, {"ok": False, "provider": None, "detail": "not configured"}
            info = getattr(obj, "info")
            base = {"provider": info.label, "mock": info.mock}
            h = getattr(obj, "health", None)
            if h is None:
                return kind, base | {"ok": True, "detail": "no probe"}
            try:
                return kind, base | await asyncio.wait_for(h(), timeout_s)
            except asyncio.TimeoutError:
                return kind, base | {"ok": False, "detail": f"health probe timed out ({timeout_s}s)"}
            except Exception as exc:
                return kind, base | {"ok": False, "detail": str(exc)[:160]}
        res = dict(await asyncio.gather(*(one(k, v) for k, v in
                                          (("asr", self.asr), ("llm", self.llm),
                                           ("vlm", self.vlm), ("tts", self.tts)))))
        import time as _t
        res["checked_at"] = _t.time()
        res["all_real_ok"] = all(res[k]["ok"] and not res[k].get("mock") for k in ("asr", "llm", "tts"))
        return res

    @property
    def any_mock(self) -> bool:
        return any(p is not None and getattr(p, "info").mock
                   for p in (self.asr, self.llm, self.tts, self.vlm))

    def labels(self) -> dict:
        d = self.describe()
        return {k: (v["label"] if isinstance(v, dict) else v) for k, v in d.items()
                if k in ("asr", "llm", "vlm", "tts", "device")}


def _is_ollama(url: str) -> bool:
    return ":11434" in url or "ollama" in url


def _endpoint_configured(url: str, key: str) -> bool:
    return bool(key) or is_local_url(url)


async def _build_asr(s: Settings, device: str, warmup: bool, notes: list[str]):
    order = {"auto": (["faster_whisper", "sherpa_moonshine"] if device == "cuda"
                      else ["sherpa_moonshine", "faster_whisper"]) + ["openai"]}.get(
        s.asr_provider, [s.asr_provider])
    ort_provider = "cuda" if device == "cuda" else "cpu"
    for name in order:
        try:
            if name == "faster_whisper":
                asr = await asyncio.to_thread(FasterWhisperASR, s.asr_model, device, s.asr_compute_type)
            elif name in ("sherpa_moonshine", "sherpa_whisper"):
                kind = name.split("_", 1)[1]
                d = s.model_path(s.sherpa_moonshine_dir if kind == "moonshine" else s.sherpa_whisper_dir)
                asr = await asyncio.to_thread(SherpaOfflineASR, d, kind, s.asr_threads, ort_provider)
            elif name == "sherpa_streaming":
                asr = await asyncio.to_thread(SherpaStreamingASR, s.model_path(s.sherpa_streaming_dir),
                                              1, ort_provider)
            elif name == "openai":
                if not s.asr_api_key:
                    raise RuntimeError("ASR_API_KEY not set")
                asr = OpenAIASR(s.asr_base_url, s.asr_api_key, s.asr_remote_model)
            elif name == "mock":
                return None
            else:
                raise ValueError(f"unknown ASR provider {name!r}")
            if warmup and hasattr(asr, "warmup"):
                await asr.warmup()
            return asr
        except Exception as exc:
            # full reason: it names the missing files and the fix, and long model paths
            # (e.g. macOS temp dirs) used to push that past a 160-char cut
            notes.append(f"ASR {name} unavailable: {exc}")
            log.warning("ASR %s unavailable: %s", name, exc)
    return None


def _build_llm(s: Settings, notes: Optional[list] = None):
    name = s.llm_provider
    if name == "auto":
        if not _endpoint_configured(s.llm_base_url, s.llm_api_key):
            if notes is not None:
                notes.append(
                    f"LLM_PROVIDER=auto found no LLM: LLM_BASE_URL={s.llm_base_url} is not local and "
                    f"LLM_API_KEY is empty{'' if ENV_FILE_LOADED else f' (no .env file at {ENV_FILE})'}. "
                    "For Ollama set LLM_PROVIDER=ollama, LLM_BASE_URL=http://localhost:11434, "
                    "LLM_MODEL=<pulled model> (python scripts/setup_env.py writes this)")
            return None
        name = "ollama" if _is_ollama(s.llm_base_url) else "openai_compat"
    if name == "ollama":
        return OllamaLLM(s.llm_base_url, s.llm_model, s.llm_max_tokens, s.llm_temperature,
                         # the session's first-token deadline (with a clear message and
                         # status events) must fire before httpx's bare ReadTimeout
                         max(s.llm_timeout_s, 30.0, s.llm_first_token_timeout_s + 5.0),
                         vision=s.llm_vision, load_options=ollama_load_options(s),
                         prime_system=s.system_prompt)
    if name == "openai_compat":
        return OpenAICompatLLM(s.llm_base_url, s.llm_api_key, s.llm_model, s.llm_max_tokens,
                               s.llm_temperature, s.llm_timeout_s, vision=s.llm_vision)
    return None  # "mock" or unknown


def os_explicit_vlm(s: Settings) -> bool:
    return s.vlm_explicit and s.vlm_base_url != s.llm_base_url


def _build_vlm(s: Settings, mock_delay_ms: float, notes: Optional[list] = None):
    name = s.vlm_provider
    if name in ("none", ""):
        return None
    if name == "mock":
        return MockVLM(mock_delay_ms)
    if name == "auto":
        # Only with an explicit VLM endpoint, or a hosted API key; never inherit a
        # token simulator's URL (it cannot see).
        if s.llm_simulated and not os_explicit_vlm(s):
            return None
        if not (s.vlm_explicit or s.vlm_api_key):
            if notes is not None:
                notes.append("VLM_PROVIDER=auto: no VLM_BASE_URL/VLM_API_KEY configured. For Ollama set "
                             "VLM_PROVIDER=ollama, VLM_BASE_URL=http://localhost:11434, VLM_MODEL=<vision model>")
            return None
        if not _endpoint_configured(s.vlm_base_url, s.vlm_api_key):
            return None
        name = "ollama" if _is_ollama(s.vlm_base_url) else "openai_compat"
    if name == "ollama":
        return OllamaVLM(s.vlm_base_url, s.vlm_model, timeout_s=s.vlm_timeout_s,
                         load_options=ollama_load_options(s))
    if name == "openai_compat":
        return OpenAICompatVLM(s.vlm_base_url, s.vlm_api_key, s.vlm_model, timeout_s=s.vlm_timeout_s)
    raise ValueError(f"unknown VLM provider {name!r}")


def _server_key(url: str) -> str:
    from urllib.parse import urlparse
    u = urlparse(url if "://" in url else "http://" + url)
    host = (u.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        host = "localhost"
    return f"{host}:{u.port or (443 if u.scheme == 'https' else 80)}"


def vlm_shares_llm_server(s: Settings, llm, vlm) -> bool:
    """Whether VLM requests compete with LLM requests on the same server.

    Ollama runs one request per model slot at a time, and on an 8 GB machine two
    different models also evict each other, so an Ollama VLM and LLM on the same host
    are treated as shared. Other servers are shared only with VLM_SHARED_WITH_LLM=true."""
    forced = str(s.vlm_shared_with_llm).strip().lower()
    if forced in ("true", "1", "yes"):
        return vlm is not None
    if forced in ("false", "0", "no") or vlm is None or llm is None:
        return False
    v_info = getattr(vlm, "info")
    l_info = getattr(getattr(llm, "primary", llm), "info")
    if v_info.mock or l_info.mock:
        return False
    # auto-detect only for Ollama, which runs one request per model slot at a time
    # (OLLAMA_NUM_PARALLEL); batching servers such as vLLM can opt in with "true".
    if v_info.name != "ollama" or l_info.name != "ollama":
        return False
    v_url = getattr(vlm, "base_url", s.vlm_base_url)
    l_url = getattr(getattr(llm, "primary", llm), "base_url", s.llm_base_url)
    return bool(v_url and l_url) and _server_key(v_url) == _server_key(l_url)


def _build_tts(s: Settings, device: str, warmup: bool, notes: list[str]):
    order = {"auto": ["openai", "piper", "espeak"]}.get(s.tts_provider, [s.tts_provider])
    for name in order:
        try:
            if name == "openai":
                if not s.tts_api_key:
                    raise RuntimeError("TTS_API_KEY not set")
                return OpenAITTS(s.tts_base_url, s.tts_api_key, s.tts_model, s.tts_voice)
            if name == "piper":
                tts = SherpaPiperTTS(s.model_path(s.piper_model_dir), s.tts_threads,
                                     provider="cuda" if device == "cuda" else "cpu")
                if warmup:
                    tts.warmup()
                return tts
            if name == "espeak":
                if not (shutil.which("espeak-ng") or shutil.which("espeak")):
                    raise RuntimeError("espeak-ng not installed")
                return EspeakTTS()
            if name == "mock":
                return None
            raise ValueError(f"unknown TTS provider {name!r}")
        except Exception as exc:
            notes.append(f"TTS {name} unavailable: {exc}")  # full reason (see _build_asr)
            log.warning("TTS %s unavailable: %s", name, exc)
    return None


class ProviderConfigError(RuntimeError):
    pass


def apply_run_mode(s: Settings) -> None:
    """RUN_MODE=mock forces every stage to its mock; RUN_MODE=real forbids mocks."""
    if s.run_mode == "mock":
        s.asr_provider = s.llm_provider = s.tts_provider = "mock"
        s.vlm_provider = "mock" if s.vlm_provider != "none" else "none"
        s.allow_mock = True
    elif s.run_mode == "real":
        s.allow_mock = False
        s.fallback_to_mock = False


async def build_providers(s: Settings, warmup: bool = True) -> Providers:
    apply_run_mode(s)
    device = resolve_device(s.device)
    notes: list[str] = []
    mock_asr = MockASR(s.mock_asr_ms)
    mock_llm = MockLLM(s.mock_llm_ttft_ms, s.mock_llm_token_ms, s.mock_llm_reply_words)
    mock_tts = MockTTS(s.tts_sample_rate, s.mock_tts_first_chunk_ms, chunk_ms=s.tts_chunk_ms)
    fb = s.fallback_to_mock

    def pick(real, mock, kind):
        if real is not None:
            return real, (mock if fb else None)
        if s.allow_mock:
            notes.append(f"{kind}: no real provider available, using labelled MOCK")
            return mock, None
        notes.append(f"{kind}: unavailable (ALLOW_MOCK=false)")
        return None, None

    real_asr = await _build_asr(s, device, warmup, notes)
    p_asr, f_asr = pick(real_asr, mock_asr, "ASR")
    asr = FallbackASR(p_asr, f_asr) if p_asr is not None else None

    real_llm = _build_llm(s, notes)
    if real_llm is not None and s.llm_simulated:  # an HTTP token simulator is not a model
        real_llm.info.mock = True
        real_llm.info.name = "simulated_http"
    p_llm, f_llm = pick(real_llm, mock_llm, "LLM")
    llm = FallbackLLM(p_llm, f_llm) if p_llm is not None else None
    if llm is not None and warmup and real_llm is not None:
        await llm.warmup()
    vision_llm = _build_vision_llm(s, real_llm, notes)
    if vision_llm is not None and warmup:
        await vision_llm.warmup()

    vlm = _build_vlm(s, s.mock_vlm_ms, notes)
    if vlm is None:
        notes.append("VLM: none configured; visual understanding unavailable")

    real_tts = await asyncio.to_thread(_build_tts, s, device, warmup, notes)
    p_tts, f_tts = pick(real_tts, mock_tts, "TTS")
    tts = FallbackTTS(p_tts or mock_tts, f_tts)
    if s.tts_cache_entries > 0:
        tts = CachedTTS(tts, s.tts_cache_max_words, s.tts_cache_entries)

    if warmup and s.verify_providers:
        problems = await verify_ollama(s, real_llm, vlm, notes, vision_llm)
        if vision_llm is not None and not vision_llm.vision:
            vision_llm = None  # it cannot see: visual turns fall back to the normal path
        if problems and s.run_mode == "real":
            raise ProviderConfigError("RUN_MODE=real but: " + "; ".join(problems))
        if vlm is not None and getattr(vlm, "_no_vision", False):
            vlm = None  # a model that cannot see must not caption

    if s.run_mode == "real":
        missing = [k for k, v in (("ASR", asr), ("LLM", llm)) if v is None or v.info.mock]
        if real_tts is None:
            missing.append("TTS")
        if s.vlm_provider not in ("none", "auto") and (vlm is None or vlm.info.mock):
            missing.append("VLM")
        if missing:
            raise ProviderConfigError(
                f"RUN_MODE=real but no real provider for: {', '.join(missing)}. "
                f"Details: {'; '.join(notes) or 'n/a'}")
    shared = vlm_shares_llm_server(s, llm, vlm)
    if shared:
        notes.append("VLM and LLM share one inference server: background captions yield to "
                     "the conversation (VLM_SHARED_WITH_LLM)")
    p = Providers(asr, llm, vlm, tts, device, mock_asr, mock_llm, mock_tts, notes, shared)
    p.vision_llm = vision_llm
    p.run_mode = s.run_mode  # type: ignore[attr-defined]
    p.selection = selection_report(s, p, notes)
    log.info("Providers: %s", p.labels())
    for k, v in p.selection.items():
        if v["status"] != "as requested":
            log.warning("%s: requested %s, running %s (%s)", k.upper(), v["requested"], v["active"],
                        v["status"])
    for n in notes:
        log.info("  note: %s", n)
    return p


def selection_report(s: Settings, p: Providers, notes: list[str]) -> dict:
    """Requested vs active provider per stage, so a fallback is never shown as the
    provider that was asked for (e.g. ASR auto -> Moonshine missing -> faster-whisper)."""
    preferred = {"asr": "sherpa_moonshine" if p.device != "cuda" else "faster_whisper",
                 "tts": "openai" if s.tts_api_key else "piper"}
    out = {}
    for k, req in (("asr", s.asr_provider), ("llm", s.llm_provider), ("vlm", s.vlm_provider),
                   ("tts", s.tts_provider)):
        obj = getattr(p, k)
        info = None if obj is None else getattr(obj, "info")
        active = "none" if info is None else info.name
        want = preferred.get(k) if req == "auto" else req
        if info is not None and info.mock:
            status = "MOCK"
        elif info is None:
            status = "unavailable"
        elif req == "auto" and k in preferred and active != want:
            status = f"fallback: preferred {want} unavailable"
        elif req not in ("auto", active) and not (req == "piper" and active == "sherpa_piper"):
            status = f"fallback from {req}"
        else:
            status = "as requested"
        why = [n for n in notes if n.upper().startswith(k.upper())]
        out[k] = {"requested": req, "active": info.label if info else "none", "status": status,
                  "reasons": why}
    return out


def ollama_load_options(s: Settings) -> dict:
    opts: dict = {}
    if s.llm_num_ctx > 0:
        opts["num_ctx"] = int(s.llm_num_ctx)
    if s.llm_num_gpu >= 0:
        opts["num_gpu"] = int(s.llm_num_gpu)
    return opts


def ollama_vision_load_options(s: Settings) -> dict:
    """Load options for VISION_LLM_MODEL: as the text model, but with its own context."""
    opts = ollama_load_options(s)
    if s.vision_llm_num_ctx > 0:
        opts["num_ctx"] = int(s.vision_llm_num_ctx)
    return opts


def _build_vision_llm(s: Settings, real_llm, notes: list[str]):
    """A second Ollama model for turns that need the camera (VISION_LLM_MODEL)."""
    if not s.vision_llm_model:
        return None
    if not isinstance(real_llm, OllamaLLM) or real_llm.info.mock:
        notes.append("VISION_LLM_MODEL is only supported with LLM_PROVIDER=ollama; ignored")
        return None
    if s.vision_llm_model == real_llm.model:
        return None  # same model: the normal path already sends it frames
    return OllamaLLM(real_llm.base_url, s.vision_llm_model, s.llm_max_tokens, s.llm_temperature,
                     max(s.llm_timeout_s, 30.0, s.llm_first_token_timeout_s + 5.0), vision=True,
                     load_options=ollama_vision_load_options(s), prime_system=s.system_prompt)


async def verify_ollama(s: Settings, llm, vlm, notes: list[str], vision_llm=None) -> list[str]:
    """Check Ollama-backed providers before the first turn: server reachable, model
    pulled, and vision capability where images will be sent. Returns problems."""
    problems: list[str] = []
    targets = []
    if llm is not None and getattr(llm, "info").name == "ollama" and not llm.info.mock:
        targets.append(("LLM", llm, bool(getattr(llm, "vision", False))))
    if vlm is not None and getattr(vlm, "info").name == "ollama":
        targets.append(("VLM", vlm, True))
    if vision_llm is not None:
        targets.append(("VISION_LLM", vision_llm, True))
    for role, obj, need_vision in targets:
        base, model = obj.base_url, obj.model
        try:
            async with httpx.AsyncClient(timeout=5.0) as c:
                tags = (await c.get(f"{base}/api/tags")).json()
                names = {m.get("name", "") for m in tags.get("models", [])}
                if model not in names and f"{model}:latest" not in names:
                    msg = (f"{role}: Ollama model {model!r} is not pulled at {base} "
                           f"(run: ollama pull {model}; available: {sorted(names)})")
                    problems.append(msg)
                    notes.append(msg)
                    continue
                caps = None
                r = await c.post(f"{base}/api/show", json={"model": model})
                if r.status_code == 200:
                    caps = r.json().get("capabilities")
        except Exception as exc:
            msg = f"{role}: Ollama not reachable at {base} ({type(exc).__name__}); start it with `ollama serve`"
            problems.append(msg)
            notes.append(msg)
            continue
        if caps is None:
            notes.append(f"{role}: Ollama {model} verified (capabilities not reported by this Ollama version)")
        elif need_vision and "vision" not in caps:
            msg = f"{role}: Ollama model {model!r} has no vision capability (capabilities: {caps})"
            problems.append(msg)
            notes.append(msg)
            if role in ("LLM", "VISION_LLM"):
                obj.vision = False  # never send images to a text-only model
            else:
                obj._no_vision = True
        else:
            notes.append(f"{role}: Ollama {model} verified (capabilities: {', '.join(caps)})")
    return problems
