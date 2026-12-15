"""Adaptive endpoint policy, speculative turns, timestamps and streaming ASR."""
from __future__ import annotations

import asyncio
import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from speech.model_files import check as model_problem

from benchmarks.fixtures import chunks, resample, silence, synth_speech, to_pcm16
from config import Settings
from inference.providers import build_providers
from ingestion.endpointing import EndpointPolicy
from session import MSG_AUDIO_TS, Session
from tests.conftest import FakeSocket, mock_settings, needs_espeak

S = Settings()
ZIPFORMER = Path(S.model_path(S.sherpa_streaming_dir))


def test_policy_fixed_and_base():
    assert EndpointPolicy("fixed", 400).with_transcript("I want to").endpoint_ms == 400
    p = EndpointPolicy("adaptive", 400, 240, 900)
    assert p.initial([]).endpoint_ms == 400 and p.initial([]).reason == "base"


def test_policy_learns_from_pauses_and_clamps():
    p = EndpointPolicy("adaptive", 400, 240, 900)
    assert p.initial([100, 120, 110, 130, 90]).endpoint_ms == 240  # short pauses -> faster, clamped
    d = p.initial([100, 600, 650, 700, 620])
    assert 700 < d.endpoint_ms <= 900 and d.reason == "pause_stats"
    assert p.initial([5000] * 6).endpoint_ms == 900


def test_policy_continuation_cue_waits_longer():
    p = EndpointPolicy("adaptive", 400, 240, 900)
    for t in ["I would like to order a", "Can you tell me what", "so um", "first, second,"]:
        assert p.with_transcript(t).endpoint_ms == 900, t
    # final punctuation does NOT shorten (Moonshine punctuates fragments)
    assert p.with_transcript("I would like to order.").endpoint_ms == 400
    assert p.with_transcript("Can you tell me what?").endpoint_ms == 900  # punctuated fragment
    assert p.with_transcript("What?").endpoint_ms == 400  # one-word question is complete


async def _session(**over):
    s = mock_settings(**over)
    p = await build_providers(s, warmup=False)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    return sess, sock, p


async def feed_ts(sess, audio, realtime=True):
    import time
    t0 = time.perf_counter()
    for k, c in enumerate(chunks(audio, 32)):
        if realtime:
            await asyncio.sleep(max(0.0, t0 + (k + 1) * 0.032 - time.perf_counter()))
        await sess.handle_bytes(bytes([MSG_AUDIO_TS]) + struct.pack("<d", time.perf_counter() * 1000)
                                + to_pcm16(c))


@needs_espeak
async def test_speculative_turn_is_held_until_endpoint_then_released():
    sess, sock, p = await _session(endpoint_mode="fixed", vad_min_silence_ms=500)
    p.mock_asr.script.append("what time is it")
    await feed_ts(sess, np.concatenate([silence(0.3), synth_speech("What time is it?"), silence(0.9)]))
    end = await sock.wait_for("turn_end", timeout=10)
    types = [e["type"] for _, e in sock.events]
    i_pause, i_endpoint = types.index("vad") and types.index("endpoint"), types.index("endpoint")
    first_transcript = types.index("transcript")
    assert first_transcript > i_endpoint, "speculative output leaked before the endpoint"
    t_endpoint = next(t for t, e in sock.events if e["type"] == "endpoint")
    assert all(t >= t_endpoint for t, _ in sock.audio), "audio sent before the endpoint"
    m = end["metrics"]
    assert m["speculative"] and m["endpoint_ms"] == 500
    assert m["last_voiced_client_ms"] is not None and m["ttfab_from_last_voice_ms"] > 500
    assert sess.spec_stats["released"] == 1


@needs_espeak
async def test_speculation_discarded_when_user_resumes():
    sess, sock, p = await _session(endpoint_mode="fixed", vad_min_silence_ms=600, merge_window_s=0.0)
    p.mock_asr.script.extend(["I would like to order", "I would like to order a pizza"])
    a, b = synth_speech("I would like to order"), synth_speech("a large pizza please")
    a = a[: np.flatnonzero(np.abs(a) > 0.01)[-1] + 1]
    await feed_ts(sess, np.concatenate([silence(0.3), a, silence(0.35), b, silence(1.0)]))
    await sock.wait_for("turn_end", timeout=10)
    assert sock.of("speculation_cancelled"), "the pause should have triggered and discarded speculation"
    assert len(sock.of("turn_end")) == 1 and len(sock.of("transcript")) == 1
    assert len([m for m in sess.conv.history if m.role == "user"]) == 1  # one turn for the whole utterance
    assert sess.spec_stats["discarded"] >= 1


@needs_espeak
async def test_client_timestamps_drive_last_voiced_time():
    sess, sock, p = await _session()
    await feed_ts(sess, np.concatenate([silence(0.3), synth_speech("Hello there."), silence(0.8)]))
    ep = await sock.wait_for("endpoint", timeout=10)
    assert ep["last_voiced_client_ms"] is not None
    import time
    assert 0 < time.perf_counter() * 1000 - ep["last_voiced_client_ms"] < 2000


@pytest.mark.skipif(bool(model_problem(str(ZIPFORMER), "streaming")),
                    reason=model_problem(str(ZIPFORMER), "streaming") or "")
async def test_streaming_asr_session_feeds_partials_on_human_speech():
    from speech.asr import SherpaStreamingASR
    asr = SherpaStreamingASR(str(ZIPFORMER))
    with wave.open(str(ZIPFORMER / "test_wavs" / "0.wav")) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        x = resample(x, w.getframerate(), 16000)
    st = asr.start()
    partials = [p for c in chunks(x, 32) if (p := st.accept(c))]
    final = st.finalize()
    assert len(partials) > 3, "no incremental partial transcripts"
    assert "YELLOW LAMPS" in final and st.compute_s < len(x) / 16000  # faster than real time
