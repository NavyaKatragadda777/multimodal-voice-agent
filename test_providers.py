"""Provider adapters against a real HTTP server (fake OpenAI/Ollama), plus the
real local models (sherpa-onnx Moonshine ASR, Piper TTS) when installed."""
from __future__ import annotations

import asyncio
import json
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from speech.model_files import check as model_problem

from benchmarks.fixtures import resample, scene_image, synth_speech
from config import Settings
from inference.llm_client import FallbackLLM, LLMError, MockLLM, OllamaLLM, OpenAICompatLLM, to_ollama_messages
from inference.providers import build_providers
from inference.vlm_client import OllamaVLM, OpenAICompatVLM, VLMError
from session import Session
from speech.asr import ASRError, OpenAIASR, SherpaOfflineASR, prepare_audio, whisper_compute_type
from speech.tts import OpenAITTS, TTSError
from tests.conftest import FakeSocket, mock_settings, needs_espeak
from tests.fake_servers import FakeServer
from vision.frame_filter import FrameFilter
from vision.visual_context import UNAVAILABLE, VisualContextManager, is_visual_question

S = Settings()
MOONSHINE = Path(S.model_path(S.sherpa_moonshine_dir))
PIPER = Path(S.model_path(S.piper_model_dir))


@pytest.fixture(scope="module")
def server():
    with FakeServer() as srv:
        yield srv


def frames(n=2):
    ff = FrameFilter()
    for i in range(n):
        ff.process(scene_image(i, 0), float(i))
    return ff.buffer.select_frames(n)


# ------------------------------------------------------------------- LLM
async def test_openai_llm_streams_incrementally(server):
    llm = OpenAICompatLLM(server.url + "/v1", "", "ok")
    times, toks = [], []
    async for t in llm.stream([{"role": "user", "content": "hi"}]):
        toks.append(t)
        times.append(time.perf_counter())
    assert "".join(toks) == "Hello there, I can help with that."
    assert times[-1] - times[0] > 0.05  # tokens arrived over time, not in one blob
    await llm.aclose()


async def test_ollama_llm_streams_and_sends_images(server):
    llm = OllamaLLM(server.url, "ok", vision=True)
    msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                          + __import__("base64").b64encode(frames(1)[0].jpeg).decode()}}]}]
    n_img = len(server.rec.images)
    out = "".join([t async for t in llm.stream(msgs)])
    assert out == "Hello there, I can help with that."
    body = server.rec.requests[-1]["body"]
    assert body["messages"][0]["content"] == "what is this?" and len(body["messages"][0]["images"]) == 1
    assert len(server.rec.images) == n_img + 1
    await llm.aclose()


def test_to_ollama_messages_strips_data_uri():
    m = to_ollama_messages([{"role": "user", "content": [{"type": "text", "text": "a"},
                            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]}])
    assert m == [{"role": "user", "content": "a", "images": ["QUJD"]}]


async def test_llm_timeout(server):
    llm = OpenAICompatLLM(server.url + "/v1", "", "hang", timeout_s=0.5)
    t0 = time.perf_counter()
    with pytest.raises(LLMError, match="timeout"):
        async for _ in llm.stream([{"role": "user", "content": "x"}]):
            pass
    assert time.perf_counter() - t0 < 2.0


async def test_llm_http_error_and_connect_error(server):
    with pytest.raises(LLMError, match="HTTP 500"):
        async for _ in OpenAICompatLLM(server.url + "/v1", "", "error500").stream([]):
            pass
    with pytest.raises(LLMError, match="cannot connect"):
        async for _ in OpenAICompatLLM("http://127.0.0.1:9/v1", "", "ok").stream([]):
            pass
    with pytest.raises(LLMError, match="HTTP 500"):
        async for _ in OllamaLLM(server.url, "error500").stream([]):
            pass


async def test_llm_mid_stream_error_is_raised_not_masked(server):
    llm = FallbackLLM(OpenAICompatLLM(server.url + "/v1", "", "midfail"), MockLLM(1, 1))
    got = []
    with pytest.raises(LLMError, match="crashed"):
        async for t in llm.stream([{"role": "user", "content": "x"}]):
            got.append(t)
    assert got == ["Hello", " there"]  # no mock text spliced into a real reply


async def test_llm_cancellation_closes_http_stream(server):
    llm = OpenAICompatLLM(server.url + "/v1", "", "slow")
    got = []

    async def consume():
        async for t in llm.stream([{"role": "user", "content": "x"}]):
            got.append(t)

    task = asyncio.create_task(consume())
    while len(got) < 2:
        await asyncio.sleep(0.01)
    n_disc = len(server.rec.disconnects)
    t0 = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    cancel_ms = (time.perf_counter() - t0) * 1000
    assert cancel_ms < 50, cancel_ms
    for _ in range(100):  # the *server* must observe the disconnect (generation stops there)
        if len(server.rec.disconnects) > n_disc:
            break
        await asyncio.sleep(0.01)
    assert len(server.rec.disconnects) > n_disc
    await llm.aclose()


async def test_fallback_policy_flags_substitution(server):
    no_fb = FallbackLLM(OpenAICompatLLM(server.url + "/v1", "", "error500"), None)
    with pytest.raises(LLMError):
        async for _ in no_fb.stream([]):
            pass
    fb = FallbackLLM(OpenAICompatLLM(server.url + "/v1", "", "error500"), MockLLM(1, 1, 3))
    out = [t async for t in fb.stream([{"role": "user", "content": "x"}])]
    assert out and fb.last_fallback and fb.last_used.mock


# ------------------------------------------------------------------- VLM
@pytest.mark.parametrize("kind", ["openai", "ollama"])
async def test_vlm_receives_real_jpeg_frames(server, kind):
    vlm = OpenAICompatVLM(server.url + "/v1", "", "ok") if kind == "openai" else OllamaVLM(server.url, "ok")
    n = len(server.rec.images)
    caption = await vlm.describe(frames(2))
    assert "saw 2 jpeg images" in caption
    assert server.rec.images[n:] == [(320, 240), (320, 240)]
    answer = await vlm.ask(frames(1), "What colour is the shirt?")
    assert "What colour is the shirt?" in answer and "saw 1 jpeg" in answer


async def test_vlm_errors_and_unavailable_state(server):
    vlm = OpenAICompatVLM(server.url + "/v1", "", "error500")
    with pytest.raises(VLMError):
        await vlm.describe(frames(1))
    ff = FrameFilter()
    ff.process(scene_image(0, 0), 0.0)
    mgr = VisualContextManager(ff, vlm, max_error_streak=2)
    for _ in range(2):
        mgr._schedule()
        await mgr._inflight
    ctx = await mgr.get_context(0)
    assert not ctx.available and "unavailable" in ctx.caption and "unavailable" in mgr.status
    none_ctx = await VisualContextManager(ff, None).get_context(0)
    assert none_ctx.caption == UNAVAILABLE and not none_ctx.available


def test_visual_question_detection():
    for q in ["What objects are visible?", "What colour is the shirt?", "How many people are visible?",
              "What is the person holding?"]:
        assert is_visual_question(q), q
    assert not is_visual_question("Tell me a joke about octopuses")


# ------------------------------------------------------------------- ASR
def test_prepare_audio_handles_formats():
    st = np.stack([np.full(1600, 0.5), np.full(1600, -0.5)], axis=1)
    assert np.allclose(prepare_audio(st), 0.0)
    assert prepare_audio(np.array([16384], dtype=np.int16))[0] == pytest.approx(0.5)
    x = prepare_audio(np.array([np.nan, np.inf, 2.0, -3.0]))
    assert list(x) == [0.0, 0.0, 1.0, -1.0] and x.dtype == np.float32


def test_whisper_compute_type_on_cpu():
    assert whisper_compute_type("cpu") in ("int8", "int8_float32", "float32")


async def test_openai_asr_sends_valid_wav(server):
    asr = OpenAIASR(server.url + "/v1", "", "whisper-1")
    r = await asr.transcribe(np.zeros(24000, dtype=np.float32))
    assert r.text == "sr=16000 ch=1 width=2 seconds=1.50"
    assert (await asr.transcribe(np.zeros(100, dtype=np.float32))).text == ""  # too short: no request
    with pytest.raises(ASRError, match="timeout"):
        await OpenAIASR(server.url + "/v1", "", "hang", timeout_s=0.4).transcribe(np.zeros(16000, np.float32))


def _wer(ref: str, hyp: str) -> float:
    r, h = ref.lower().split(), "".join(c for c in hyp.lower() if c.isalnum() or c == " ").split()
    d = np.arange(len(h) + 1)
    for i, rw in enumerate(r, 1):
        prev, d[0] = d.copy(), i
        for j, hw in enumerate(h, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (rw != hw))
    return d[len(h)] / max(1, len(r))


@pytest.mark.skipif(bool(model_problem(str(MOONSHINE), "moonshine")),
                    reason=model_problem(str(MOONSHINE), "moonshine") or "")
async def test_real_moonshine_asr_on_human_speech():
    asr = SherpaOfflineASR(str(MOONSHINE), "moonshine")
    with wave.open(str(MOONSHINE / "test_wavs" / "0.wav")) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        x = resample(x, w.getframerate(), 16000)
    r = await asr.transcribe(x)
    ref = (MOONSHINE / "test_wavs" / "trans.txt").read_text().splitlines()[0].split(" ", 1)[1]
    assert _wer(ref, r.text) < 0.15, (r.text, ref)
    assert not r.provider.mock and r.provider.name == "sherpa_moonshine"


@needs_espeak
@pytest.mark.skipif(bool(model_problem(str(MOONSHINE), "moonshine")),
                    reason=model_problem(str(MOONSHINE), "moonshine") or "")
async def test_real_moonshine_asr_on_synthetic_speech():
    asr = SherpaOfflineASR(str(MOONSHINE), "moonshine")
    r = await asr.transcribe(synth_speech("How many people are visible in the room?"))
    assert _wer("how many people are visible in the room", r.text) < 0.35, r.text


# ------------------------------------------------------------------- TTS
async def test_openai_tts_keeps_sample_alignment(server):
    tts = OpenAITTS(server.url + "/v1", "", "tts-1", "alloy")
    chunks = [c async for c in tts.stream("hello")]
    assert all(len(c) % 2 == 0 for c in chunks) and sum(map(len, chunks)) == 48000
    with pytest.raises(TTSError, match="HTTP 500"):
        async for _ in OpenAITTS(server.url + "/v1", "", "error500", "alloy").stream("x"):
            pass


@pytest.mark.skipif(bool(model_problem(str(PIPER), "piper")), reason=model_problem(str(PIPER), "piper") or "")
async def test_real_piper_tts_streams_and_cancels():
    from speech.tts import SherpaPiperTTS
    tts = SherpaPiperTTS(str(PIPER))
    t0 = time.perf_counter()
    first = None
    total = 0
    async for pcm in tts.stream("Hello. This is a real neural voice."):
        first = first or (time.perf_counter() - t0)
        total += len(pcm)
    assert total / 2 / tts.sample_rate > 1.0 and first < 2.0

    async def consume():  # cancel after the first sentence: the worker thread must stop
        async for _ in tts.stream("One. Two three four. Five six seven eight. Nine ten."):
            await asyncio.sleep(10)
    task = asyncio.create_task(consume())
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    t1 = time.perf_counter()
    acquired = await asyncio.to_thread(tts._lock.acquire, True, 3.0)  # thread released the voice
    assert acquired and time.perf_counter() - t1 < 1.0
    tts._lock.release()


# ------------------------------------------------- session with HTTP providers
async def _http_session(server, model="ok", **over):
    s = mock_settings(llm_provider="openai_compat", llm_base_url=server.url + "/v1", llm_model=model,
                      vlm_provider="openai_compat", vlm_base_url=server.url + "/v1", vlm_model="ok", **over)
    p = await build_providers(s, warmup=False)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    return sess, sock, p


async def test_session_with_http_llm_and_vlm_visual_question(server):
    # text-only LLM: a vision LLM is given the frames instead of a VQA call (tested below)
    sess, sock, p = await _http_session(server, vlm_qa_policy="always", llm_vision=False)
    assert not p.llm.info.mock and not p.vlm.info.mock
    for i in range(3):
        sess.video.push(scene_image(i, 0))
    await asyncio.sleep(0.5)
    await sess.handle_text('{"type":"text","text":"What is the person holding?"}')
    end = await sock.wait_for("turn_end", timeout=10)
    m = end["metrics"]
    assert m["visual_question"] and m["vision_qa_ms"] is not None and m["visual_available"]
    assert "openai_compat:ok [LOCAL]" in m["providers"]["llm"] and not m["fallback"]
    va = sock.of("visual_answer")[-1]
    assert "jpeg images" in va["answer"] and "What is the person holding?" in va["answer"]
    llm_req = [r for r in server.rec.requests if r["path"] == "chat" and r["body"].get("stream")][-1]
    assert "Vision model answer to the user's question: saw" in llm_req["body"]["messages"][-1]["content"]
    await sess.close()


async def test_session_reports_error_instead_of_mock_when_llm_fails(server):
    sess, sock, p = await _http_session(server, model="error500")
    await sess.handle_text('{"type":"text","text":"hello"}')
    err = await sock.wait_for("error", timeout=10)
    assert "HTTP 500" in err["message"]
    assert not sock.of("assistant_delta") and not sock.audio  # no silent mock reply
    await sess.close()


async def test_barge_in_cancels_real_http_stream(server):
    sess, sock, p = await _http_session(server, model="slow", merge_window_s=0.0)
    p.mock_tts.speedup = 1.0
    await sess.handle_text('{"type":"text","text":"tell me something long"}')
    await sock.wait_for("first_audio", timeout=10)
    n_disc = len(server.rec.disconnects)
    await sess.handle_text('{"type":"interrupt"}')
    m = await sock.wait_for("interrupt_metrics")
    assert m["generation_cancel_ms"] < 150, m
    for _ in range(100):
        if len(server.rec.disconnects) > n_disc:
            break
        await asyncio.sleep(0.01)
    assert len(server.rec.disconnects) > n_disc, "LLM server never saw the cancellation"
    await sess.close()


async def test_concurrent_users_with_http_llm(server):
    s = mock_settings(llm_provider="openai_compat", llm_base_url=server.url + "/v1", llm_model="ok")
    p = await build_providers(s, warmup=False)
    socks = [FakeSocket() for _ in range(6)]
    sessions = [Session(s, p, k.send_text, k.send_bytes) for k in socks]
    for x in sessions:
        await x.start()
    for i, x in enumerate(sessions):
        await x.handle_text(json.dumps({"type": "text", "text": f"user {i}"}))
    ends = await asyncio.gather(*(k.wait_for("turn_end", 15) for k in socks))
    for i, (k, e) in enumerate(zip(socks, ends)):
        assert e["metrics"]["ttfab_ms"] > 0
        assert "".join(d["text"] for d in k.of("assistant_delta")) == "Hello there, I can help with that."
        assert k.of("transcript")[0]["text"] == f"user {i}"
    for x in sessions:
        await x.close()


async def test_build_providers_never_picks_mock_vlm_by_default():
    s = mock_settings(vlm_provider="auto", llm_api_key="", vlm_api_key="", vlm_base_url="https://api.openai.com/v1")
    p = await build_providers(s, warmup=False)
    assert p.vlm is None and not p.describe()["vision_available"]
    assert any("visual understanding unavailable" in n for n in p.notes)


async def test_stale_caption_triggers_vqa_for_text_only_llm(server):
    sess, sock, p = await _http_session(server, vlm_qa_policy="stale", vlm_qa_max_caption_age_s=0.0,
                                        llm_vision=False)
    sess.video.push(scene_image(1, 0))
    await asyncio.sleep(0.5)
    await sess.handle_text('{"type":"text","text":"What is the person holding?"}')
    m = (await sock.wait_for("turn_end", timeout=10))["metrics"]
    assert m["visual_question"] and not m["images_to_llm"]
    assert not m["vision_qa_skipped"] and m["vision_qa_ms"] is not None
    va = sock.of("visual_answer")[-1]
    assert "What is the person holding?" in va["answer"]  # the VLM really got the question
    llm_req = [r for r in server.rec.requests if r["path"] == "chat" and r["body"].get("stream")][-1]
    assert "Vision model answer to the user's question: saw" in llm_req["body"]["messages"][-1]["content"]
    await sess.close()


async def test_vision_llm_gets_frames_instead_of_vqa(server):
    """With LLM_VISION=true the LLM sees the frame itself: no serial VQA call, and the
    turn is not counted as a skipped VQA (this is what a developer .env produced)."""
    sess, sock, p = await _http_session(server, vlm_qa_policy="always", llm_vision=True)
    n0 = len(server.rec.requests)  # the fake server is shared by the whole module
    for i in range(3):
        sess.video.push(scene_image(i, 0))
    await asyncio.sleep(0.5)
    await sess.handle_text('{"type":"text","text":"What is the person holding?"}')
    m = (await sock.wait_for("turn_end", timeout=10))["metrics"]
    assert m["visual_question"] and m["images_to_llm"]
    assert m["vision_qa_ms"] is None and not m["vision_qa_skipped"] and not sock.of("visual_answer")
    reqs = [r for r in server.rec.requests[n0:] if r["path"] == "chat"]
    assert not [r for r in reqs if not r["body"].get("stream")
                and "What is the person holding?" in json.dumps(r["body"])]  # no VQA request
    llm_content = reqs[-1]["body"]["messages"][-1]["content"]
    assert isinstance(llm_content, list) and any(c.get("type") == "image_url" for c in llm_content)
    await sess.close()


async def test_vqa_policy_stale_skips_when_caption_fresh_and_asks_when_stale(server):
    sess, sock, p = await _http_session(server, vlm_qa_policy="stale", vlm_qa_max_caption_age_s=5.0,
                                        llm_vision=False)  # VQA applies to text-only LLMs
    sess.video.push(scene_image(0, 0))
    await asyncio.sleep(0.5)  # background caption made from the kept frame
    await sess.handle_text('{"type":"text","text":"What is the person holding?"}')
    m = (await sock.wait_for("turn_end", timeout=10))["metrics"]
    assert m["visual_question"] and m["vision_qa_skipped"] and m["vision_qa_ms"] is None
    assert m["caption_age_s"] is not None and m["caption_age_s"] < 5.0
    sess.s.vlm_qa_max_caption_age_s = 0.0  # every caption is now "stale"
    await sess.handle_text('{"type":"text","text":"What colour is the shirt?"}')
    m2 = (await sock.wait_for("turn_end", timeout=10, n=2))["metrics"]
    assert not m2["vision_qa_skipped"] and m2["vision_qa_ms"] is not None
    await sess.close()
