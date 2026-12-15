from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import os

import pytest

# Tests must not depend on the developer's .env (LLM_VISION, RUN_MODE=real, VLM_* ...):
# set before config.py is imported. Variables exported in the shell still apply.
os.environ.setdefault("VOICE_AGENT_SKIP_DOTENV", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Settings  # noqa: E402
from benchmarks.fixtures import synth_speech  # noqa: E402

HAS_ESPEAK = synth_speech("test") is not None
needs_espeak = pytest.mark.skipif(not HAS_ESPEAK, reason="espeak-ng not installed")


def mock_settings(**over) -> Settings:
    s = Settings.from_env()
    s.asr_provider = "mock"
    s.llm_provider = "mock"
    s.vlm_provider = "mock"
    s.mock_llm_reply_words = 14
    s.mock_vlm_ms = 5
    s.tts_provider = "mock"
    s.llm_api_key = s.vlm_api_key = s.tts_api_key = s.asr_api_key = ""
    s.mock_asr_ms = 5
    s.mock_llm_ttft_ms = 20
    s.mock_llm_token_ms = 2
    s.mock_tts_first_chunk_ms = 10
    s.mock_vlm_ms = 5
    for k, v in over.items():
        setattr(s, k, v)
    return s


@pytest.fixture
def settings() -> Settings:
    return mock_settings()


class FakeSocket:
    """Collects what a Session sends, with arrival timestamps."""

    def __init__(self) -> None:
        self.events: list[tuple[float, dict]] = []
        self.audio: list[tuple[float, bytes]] = []
        self.closed = False

    async def send_text(self, s: str) -> None:
        if self.closed:
            raise RuntimeError("socket closed")
        self.events.append((time.perf_counter(), json.loads(s)))

    async def send_bytes(self, b: bytes) -> None:
        if self.closed:
            raise RuntimeError("socket closed")
        self.audio.append((time.perf_counter(), b))

    def of(self, typ: str) -> list[dict]:
        return [e for _, e in self.events if e["type"] == typ]

    async def wait_for(self, typ: str, timeout: float = 5.0, n: int = 1) -> dict:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            found = self.of(typ)
            if len(found) >= n:
                return found[n - 1]
            await asyncio.sleep(0.005)
        raise TimeoutError(f"no {typ!r} event within {timeout}s; got {[e['type'] for _, e in self.events]}")
