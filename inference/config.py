"""Central, reproducible configuration loaded from environment variables.

All settings come from the process environment (optionally populated from a
``.env`` file). No credentials are hardcoded; see ``.env.example``.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

ENV_FILE = Path(__file__).with_name(".env")  # always the project's .env, whatever the cwd
ENV_FILE_LOADED = False
try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv

    # override=False: variables already exported in the shell win over .env.
    # VOICE_AGENT_SKIP_DOTENV=1 (set by tests/conftest.py) keeps a developer's .env
    # (e.g. LLM_VISION=true, RUN_MODE=real) out of the test suite.
    if not os.getenv("VOICE_AGENT_SKIP_DOTENV"):
        ENV_FILE_LOADED = bool(load_dotenv(ENV_FILE, override=False))
except Exception:  # pragma: no cover - dotenv missing is fine
    pass

PROJECT_ROOT = Path(__file__).resolve().parent


def _env(name: str, default: Any) -> Any:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass
class Settings:
    # --- server -----------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # --- device -----------------------------------------------------------
    device: str = "auto"  # auto | cpu | cuda

    # --- audio / VAD ------------------------------------------------------
    input_sample_rate: int = 16000  # browser downsamples to this
    vad_backend: str = "auto"  # auto | silero | energy
    vad_model_path: str = str(PROJECT_ROOT / "models" / "silero_vad.onnx")
    vad_threshold: float = 0.5
    vad_neg_threshold: float = 0.35
    vad_min_speech_ms: int = 96
    vad_min_silence_ms: int = 400  # fixed endpoint / adaptive starting point
    endpoint_mode: str = "adaptive"  # adaptive | fixed
    endpoint_min_ms: int = 240  # adaptive lower bound (complete sentence)
    endpoint_max_ms: int = 900  # adaptive upper bound (trailing "and", "um", ...)
    speculative_turns: bool = True  # start ASR/LLM/TTS at a short pause, gate output
    speculative_pause_ms: int = 160  # silence that triggers the speculative turn
    # Continuation merge: speech that resumes within this many seconds of the end of the
    # previous input (last voiced sample, or typed message arrival) is merged with it.
    merge_window_s: float = 2.0
    merge_carry_ttl_s: float = 10.0  # carried words expire if no voice turn consumes them
    merge_max_heard_ms: int = 600  # no merge if the reply was audible longer than this
    vad_preroll_ms: int = 300
    vad_max_utterance_s: float = 30.0
    barge_in_min_speech_ms: int = 64
    vad_near_field_gate: bool = True  # suppress speech-like background (TV / other talkers)

    # --- video / frame filtering -----------------------------------------
    video_sample_fps: float = 5.0  # max frames/s evaluated by the filter
    frame_dup_hamming: int = 4  # dHash distance <= this => duplicate
    frame_similarity_threshold: float = 0.04  # mean abs diff below => similar
    frame_scene_threshold: float = 0.35  # histogram distance => scene change
    frame_keepalive_s: float = 5.0  # force-keep a frame at least this often
    frame_local_threshold: float = 0.08  # max compensated residual over 1/8-frame windows
    frame_min_sample_fps: float = 2.0  # adaptive sampling floor when the scene is static
    frame_max_keep_rate: float = 2.0  # content-change frames kept per second
    frame_pan_keep_frac: float = 0.25  # camera pan: keep after this fraction of new view
    frame_buffer_size: int = 8
    frame_max_for_vlm: int = 2
    frame_queue_size: int = 2  # bounded ingestion queue (drop-oldest)

    # --- providers --------------------------------------------------------
    asr_provider: str = "auto"  # auto | faster_whisper | sherpa_moonshine | sherpa_whisper | sherpa_streaming | openai | mock
    asr_threads: int = 2
    incremental_asr: bool = True  # reuse transcripts of segments cut at real pauses
    asr_background_s: float = 3.0  # transcribe ahead once this much uncached speech is pending
    models_dir: str = str(PROJECT_ROOT / "models")
    sherpa_moonshine_dir: str = "sherpa-onnx-moonshine-tiny-en-int8"
    sherpa_whisper_dir: str = "sherpa-onnx-whisper-tiny.en"
    sherpa_streaming_dir: str = "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
    asr_model: str = "base.en"
    asr_compute_type: str = "auto"

    llm_provider: str = "auto"  # auto | openai_compat | ollama | mock
    llm_vision: bool = False  # LLM accepts images (GPT-4o, qwen2.5vl, gemma3 ...)
    vlm_explicit: bool = False  # set when VLM_BASE_URL / VLM_PROVIDER were given explicitly
    llm_simulated: bool = False  # endpoint is a token simulator (benchmarks/fake_llm_server.py): label MOCK
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_max_tokens: int = 160
    llm_temperature: float = 0.6
    llm_timeout_s: float = 20.0

    vlm_provider: str = "auto"  # auto | openai_compat | ollama | mock | none
    vlm_base_url: str = ""  # defaults to llm_base_url
    vlm_api_key: str = ""  # defaults to llm_api_key
    vlm_model: str = "gpt-4o-mini"
    vision_mode: str = "hybrid"  # caption | direct | hybrid (captions + frames/VQA for visual questions)
    vlm_qa_timeout_s: float = 1.5
    vlm_qa_policy: str = "stale"  # always | stale (only if caption missing/older than max age) | never
    vlm_qa_max_caption_age_s: float = 2.0
    vlm_min_interval_s: float = 1.5
    vlm_timeout_s: float = 20.0
    # Coordination when the VLM and LLM run on the same inference server (e.g. one
    # Ollama with one model slot): auto = detect from base URLs; true / false force it.
    vlm_shared_with_llm: str = "auto"
    # Background captioning: background | off | auto. auto = off when the VLM shares the
    # LLM's server AND the LLM can see (it then looks at the frame itself, only for
    # visual questions), otherwise background.
    vlm_caption_mode: str = "auto"
    # When shared, background captions may occupy at most this fraction of the server
    # (next caption waits >= last_caption_duration * (1/duty - 1)).
    vlm_max_duty: float = 0.33
    vlm_error_backoff_max_s: float = 60.0
    # Frames attached to a vision LLM for visual questions: always | stale (only when the
    # caption is missing or stale) | never | auto (stale when shared, else always).
    llm_image_policy: str = "auto"
    # Ollama load options, sent identically on every request to a model (a change makes
    # Ollama reload it). 0 / -1 = Ollama's default. A smaller context needs less memory,
    # which on an 8 GB Mac can let more layers run on the GPU (see `ollama ps`).
    llm_num_ctx: int = 0
    llm_num_gpu: int = -1
    # Context for VISION_LLM_MODEL. Image tokens are large: one JPEG plus history can
    # exceed a text-sized context and Ollama then returns HTTP 400. 0 = use llm_num_ctx.
    # The vision model is a separate Ollama instance, so a different value here does not
    # make Ollama reload the text model.
    vision_llm_num_ctx: int = 0
    # Optional second Ollama model for visual turns: LLM_MODEL (e.g. gemma3:1b) answers
    # ordinary turns, VISION_LLM_MODEL (e.g. qwen2.5vl:3b) answers questions about the
    # camera with the frame attached. Empty = LLM_MODEL handles both (if it can see).
    vision_llm_model: str = ""
    llm_first_token_timeout_s: float = 30.0  # deadline for the first LLM token, incl. queueing
    llm_status_interval_s: float = 2.0  # "waiting for model" status events while waiting

    tts_provider: str = "auto"  # auto | openai | piper | espeak | mock
    piper_model_dir: str = "vits-piper-en_US-amy-low"
    tts_threads: int = 2
    tts_base_url: str = ""  # defaults to llm_base_url
    tts_api_key: str = ""  # defaults to llm_api_key
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "alloy"
    tts_sample_rate: int = 24000
    tts_chunk_ms: int = 40
    tts_first_phrase_words: int = 5  # flush first phrase early to cut TTFAB
    first_phrase_max_wait_ms: float = 150.0  # after the first token, flush >= 3 words anyway
    tts_cache_entries: int = 128  # LRU of synthesized short phrases (openers); 0 disables
    tts_cache_max_words: int = 4

    asr_base_url: str = ""
    asr_api_key: str = ""
    asr_remote_model: str = "whisper-1"

    # --- mock-mode timing (simulated, NOT real model performance) --------
    mock_asr_ms: float = 40.0
    mock_llm_ttft_ms: float = 120.0
    mock_llm_token_ms: float = 15.0
    mock_tts_first_chunk_ms: float = 60.0
    mock_vlm_ms: float = 80.0
    mock_llm_reply_words: int = 0  # 0 = full template (tests use short replies)

    # --- mock policy --------------------------------------------------------
    run_mode: str = "auto"  # auto | real (refuse to start with any mock) | mock (force all mocks)
    # WebSocket transport. The receive loop only queues messages; a worker processes
    # them, so slow processing cannot stop the socket from being read (which made
    # uvicorn close it with 1011 "keepalive ping timeout").
    ws_ping_interval_s: float = 20.0
    ws_ping_timeout_s: float = 30.0
    ws_backlog_warn_s: float = 2.0  # warn when inbound messages wait longer than this
    loop_lag_warn_ms: float = 250.0
    health_interval_s: float = 30.0  # provider health probes; also keeps HTTP connections warm
    verify_providers: bool = True  # at startup: Ollama reachable, model pulled, vision capability
    allow_mock: bool = True  # pick a (labelled) mock at startup if no real provider exists
    fallback_to_mock: bool = False  # substitute a mock when a real provider FAILS (flagged per turn)

    # --- conversation -----------------------------------------------------
    system_prompt: str = (
        "You are a concise, friendly real-time voice assistant that can see "
        "the user through their webcam. Answer in one to three short spoken "
        "sentences. Do not use markdown or lists."
    )
    max_history_turns: int = 8

    # --- metrics ----------------------------------------------------------
    metrics_dir: str = str(PROJECT_ROOT / "reports" / "results")

    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            if f.name == "extra":
                continue
            default = f.default if f.default is not None else ""
            kwargs[f.name] = _env(f.name.upper(), default)
        s = cls(**kwargs)
        s.vlm_explicit = bool(os.getenv("VLM_BASE_URL")) or s.vlm_provider not in ("auto", "")
        s.vlm_base_url = s.vlm_base_url or s.llm_base_url
        s.vlm_api_key = s.vlm_api_key or s.llm_api_key
        s.tts_base_url = s.tts_base_url or s.llm_base_url
        s.tts_api_key = s.tts_api_key or s.llm_api_key
        s.asr_base_url = s.asr_base_url or s.llm_base_url
        s.asr_api_key = s.asr_api_key or s.llm_api_key
        return s

    def model_path(self, sub: str) -> str:
        """Absolute path of a model: absolute settings are kept, relative ones are under
        MODELS_DIR (default: <project>/models, independent of the working directory)."""
        p = Path(os.path.expandvars(os.path.expanduser(sub)))
        base = Path(os.path.expandvars(os.path.expanduser(self.models_dir)))
        if not base.is_absolute():
            base = PROJECT_ROOT / base
        return str(p if p.is_absolute() else base / p)

    def public_dict(self) -> dict[str, Any]:
        """Settings safe to expose to the browser (no secrets)."""
        d = asdict(self)
        for k in list(d):
            if "api_key" in k:
                d[k] = "***" if d[k] else ""
        return d


def resolve_device(preference: str = "auto") -> str:
    """Return 'cuda' only when it is actually usable; never assume CUDA."""
    if preference == "cpu":
        return "cpu"
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    try:
        import ctranslate2  # type: ignore

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:
        pass
    if preference == "cuda":
        logging.getLogger(__name__).warning(
            "DEVICE=cuda requested but CUDA is unavailable; falling back to CPU"
        )
    return "cpu"


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


settings = Settings.from_env()
