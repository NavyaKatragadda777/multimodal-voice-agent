"""Rate limits, transient failures, malformed responses, health checks, run modes."""
from __future__ import annotations

import time

import numpy as np
import pytest

from inference.http_utils import RetryPolicy, parse_retry_after
from inference.llm_client import LLMError, OllamaLLM, OpenAICompatLLM
from inference.providers import ProviderConfigError, build_providers
from inference.vlm_client import OpenAICompatVLM, VLMError
from speech.asr import ASRError, OpenAIASR
from speech.tts import OpenAITTS, TTSError
from tests.conftest import mock_settings
from tests.fake_servers import FakeServer
from tests.test_providers import frames


@pytest.fixture(scope="module")
def server():
    with FakeServer() as srv:
        yield srv


def test_parse_retry_after():
    assert parse_retry_after("2") == 2.0 and parse_retry_after(None) is None
    assert parse_retry_after("garbage") is None


async def test_rate_limit_retried_with_retry_after(server):
    llm = OpenAICompatLLM(server.url + "/v1", "", "ratelimit_once")
    t0 = time.perf_counter()
    out = "".join([t async for t in llm.stream([{"role": "user", "content": "x"}])])
    assert out.startswith("Hello") and time.perf_counter() - t0 >= 0.1  # honoured Retry-After


async def test_transient_503_retried_ollama(server):
    out = "".join([t async for t in OllamaLLM(server.url, "busy_once").stream([{"role": "user", "content": "x"}])])
    assert out.startswith("Hello")


async def test_persistent_rate_limit_surfaces_status(server):
    llm = OpenAICompatLLM(server.url + "/v1", "", "ratelimit_always",
                          retry=RetryPolicy(max_retries=2, budget_s=1.0))
    with pytest.raises(LLMError) as ei:
        async for _ in llm.stream([]):
            pass
    assert ei.value.status == 429 and ei.value.retry_after == pytest.approx(0.1)


async def test_retry_budget_is_respected(server):
    llm = OpenAICompatLLM(server.url + "/v1", "", "ratelimit_always",
                          retry=RetryPolicy(max_retries=5, budget_s=0.05))
    t0 = time.perf_counter()
    with pytest.raises(LLMError):
        async for _ in llm.stream([]):
            pass
    assert time.perf_counter() - t0 < 0.5  # Retry-After 0.1 s exceeds the 0.05 s budget: no retry


@pytest.mark.parametrize("cls", ["openai", "ollama"])
async def test_malformed_stream_raises(server, cls):
    llm = OpenAICompatLLM(server.url + "/v1", "", "malformed") if cls == "openai" else OllamaLLM(server.url, "malformed")
    with pytest.raises(LLMError, match="empty or malformed"):
        async for _ in llm.stream([{"role": "user", "content": "x"}]):
            pass
    assert llm.stats["malformed_lines"] >= 2


async def test_truncated_stream_is_flagged_not_hidden(server):
    llm = OpenAICompatLLM(server.url + "/v1", "", "truncated")
    out = "".join([t async for t in llm.stream([{"role": "user", "content": "x"}])])
    assert out == "Hello there," and llm.stats["truncated_streams"] == 1


async def test_vlm_malformed_and_non_json(server):
    with pytest.raises(VLMError, match="malformed"):
        await OpenAICompatVLM(server.url + "/v1", "", "vlm_malformed").describe(frames(1))
    with pytest.raises(VLMError, match="not JSON"):
        await OpenAICompatVLM(server.url + "/v1", "", "vlm_notjson").describe(frames(1))


async def test_asr_malformed_and_tts_error_body(server):
    with pytest.raises(ASRError, match="malformed"):
        await OpenAIASR(server.url + "/v1", "", "asr_malformed").transcribe(np.zeros(16000, np.float32))
    with pytest.raises(TTSError, match="expected PCM"):
        async for _ in OpenAITTS(server.url + "/v1", "", "json200", "alloy").stream("hi"):
            pass
    out = [c async for c in OpenAITTS(server.url + "/v1", "", "ratelimit_once", "alloy").stream("hi")]
    assert sum(map(len, out)) == 48000  # 429 retried, then full audio


async def test_health_checks(server):
    assert (await OpenAICompatLLM(server.url + "/v1", "", "ok").health())["ok"]
    assert (await OllamaLLM(server.url, "llava:7b").health())["ok"]
    h = await OllamaLLM(server.url, "missing-model").health()
    assert not h["ok"] and "not pulled" in h["detail"]
    down = await OpenAICompatLLM("http://127.0.0.1:9/v1", "", "x").health()
    assert not down["ok"] and down["latency_ms"] < 3000


async def test_providers_health_aggregate(server):
    s = mock_settings(llm_provider="openai_compat", llm_base_url=server.url + "/v1", llm_model="ok",
                      tts_provider="espeak")
    p = await build_providers(s, warmup=False)
    h = await p.health()
    assert h["llm"]["ok"] and not h["llm"]["mock"] and h["asr"]["mock"]
    assert h["tts"]["ok"] and "bytes synthesized" in h["tts"]["detail"]
    assert h["all_real_ok"] is False  # ASR is a mock


async def test_run_mode_real_refuses_mocks():
    s = mock_settings(run_mode="real", llm_provider="auto", llm_api_key="",
                      llm_base_url="https://api.openai.com/v1", asr_provider="mock")
    with pytest.raises(ProviderConfigError, match="RUN_MODE=real"):
        await build_providers(s, warmup=False)


async def test_run_mode_mock_forces_mocks(server):
    s = mock_settings(run_mode="mock", llm_provider="openai_compat", llm_base_url=server.url + "/v1")
    p = await build_providers(s, warmup=False)
    assert p.llm.info.mock and p.asr.info.mock and p.tts.info.mock and p.describe()["run_mode"] == "mock"


def test_health_endpoint():
    from fastapi.testclient import TestClient
    from app import create_app
    with TestClient(create_app(mock_settings(health_interval_s=0))) as c:
        h = c.get("/api/providers/health?refresh=true").json()
        assert set(h) >= {"asr", "llm", "vlm", "tts", "all_real_ok"} and h["llm"]["mock"]
