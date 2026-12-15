"""End-to-end WebSocket / pipeline integration tests (mock models, real VAD)."""
from __future__ import annotations

import asyncio
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import create_app
from benchmarks.fixtures import chunks, scene_image, silence, synth_speech, to_pcm16
from inference.llm_client import FallbackLLM, MockLLM
from inference.providers import build_providers
from session import MSG_AUDIO, MSG_VIDEO, Session
from speech.audio_streamer import pack_chunk, unpack_chunk
from speech.tts import FallbackTTS, MockTTS
from tests.conftest import FakeSocket, mock_settings, needs_espeak


@pytest.fixture
def client():
    app = create_app(mock_settings())
    with TestClient(app) as c:
        yield c


def recv_json(ws, typ, limit=2000):
    for _ in range(limit):
        m = ws.receive()
        if m.get("text"):
            d = json.loads(m["text"])
            if d["type"] == typ:
                return d
    raise AssertionError(f"{typ} not received")


def test_health_and_frontend(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.json()["mock"] is True
    assert "Multimodal Voice Agent" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    cfg = client.get("/api/config").json()
    assert all(v in ("", "***") for k, v in cfg.items() if "api_key" in k)


def test_ws_ready_ping_and_errors(client):
    with client.websocket_connect("/ws") as ws:
        ready = recv_json(ws, "ready")
        assert ready["vad"] in ("silero", "energy") and ready["mock"] is True
        ws.send_text(json.dumps({"type": "ping", "t": 123}))
        assert recv_json(ws, "pong")["t"] == 123
        ws.send_text("{not json")
        assert "invalid JSON" in recv_json(ws, "error")["message"]
        ws.send_text(json.dumps({"type": "bogus"}))
        assert "unknown" in recv_json(ws, "error")["message"]


@needs_espeak
def test_ws_full_voice_turn_with_video(client):
    with client.websocket_connect("/ws") as ws:
        recv_json(ws, "ready")
        for i in range(5):
            ws.send_bytes(bytes([MSG_VIDEO]) + scene_image(0, 0, seed=i))
        ws.send_bytes(bytes([MSG_VIDEO]) + b"not a jpeg")
        audio = np.concatenate([silence(0.4), synth_speech("What color is my shirt?"), silence(0.8)])
        for c in chunks(audio, 32):
            ws.send_bytes(bytes([MSG_AUDIO]) + to_pcm16(c))
        seqs, events = [], []
        while True:
            m = ws.receive()
            if m.get("bytes"):
                turn, seq, sr, pcm = unpack_chunk(m["bytes"])
                seqs.append(seq)
                assert len(pcm) % 2 == 0 and sr > 0
                continue
            d = json.loads(m["text"])
            events.append(d["type"])
            if d["type"] == "turn_end":
                metrics = d["metrics"]
                break
        assert events.index("vad") < events.index("turn_start") < events.index("transcript")
        assert seqs == list(range(len(seqs))) and len(seqs) > 5  # ordered, no gaps
        assert metrics["ttfab_ms"] > 0 and metrics["mock"] is True
    m = client.get("/api/metrics").json()
    assert m["summary"]["turns"] >= 1


def test_disconnect_mid_turn_is_clean(client):
    with client.websocket_connect("/ws") as ws:
        recv_json(ws, "ready")
        ws.send_text(json.dumps({"type": "text", "text": "a long answer please"}))
        recv_json(ws, "turn_start")
    time.sleep(0.5)
    assert client.get("/api/health").json()["sessions"] == 0
    with client.websocket_connect("/ws") as ws:  # server still healthy
        recv_json(ws, "ready")


def test_concurrent_sessions_are_isolated(client):
    with client.websocket_connect("/ws") as a, client.websocket_connect("/ws") as b:
        recv_json(a, "ready"); recv_json(b, "ready")
        a.send_text(json.dumps({"type": "text", "text": "alpha"}))
        b.send_text(json.dumps({"type": "text", "text": "bravo"}))
        ta = recv_json(a, "transcript"); tb = recv_json(b, "transcript")
        assert ta["text"] == "alpha" and tb["text"] == "bravo"
        assert recv_json(a, "turn_end")["turn_id"] == 1
        assert recv_json(b, "turn_end")["turn_id"] == 1


async def test_many_concurrent_sessions_in_process():
    s = mock_settings()
    p = await build_providers(s, warmup=False)
    socks = [FakeSocket() for _ in range(8)]
    sessions = [Session(s, p, k.send_text, k.send_bytes) for k in socks]
    for sess in sessions:
        await sess.start()
    for i, sess in enumerate(sessions):
        await sess.handle_text(json.dumps({"type": "text", "text": f"user {i}"}))
    ends = await asyncio.gather(*(k.wait_for("turn_end", 10) for k in socks))
    assert all(e["metrics"]["ttfab_ms"] > 0 for e in ends)
    for k in socks:
        turn_ids = {unpack_chunk(b)[0] for _, b in k.audio}
        assert turn_ids == {1}
    for sess in sessions:
        await sess.close()


async def test_llm_failure_falls_back():
    s = mock_settings()
    p = await build_providers(s, warmup=False)
    bad = MockLLM(5, 1)
    bad.fail_next = True
    bad.info.name = "failing"
    p.llm = FallbackLLM(bad, MockLLM(5, 1))
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    await sess.handle_text('{"type":"text","text":"hi"}')
    end = await sock.wait_for("turn_end")
    assert end["metrics"]["ttfab_ms"] > 0 and p.llm.fallback_count == 1
    await sess.close()


async def test_tts_failure_falls_back_and_error_without_fallback():
    s = mock_settings()
    p = await build_providers(s, warmup=False)
    bad = MockTTS(first_chunk_ms=1)
    bad.fail_next = True
    p.tts = FallbackTTS(bad, MockTTS(first_chunk_ms=1))
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    await sess.handle_text('{"type":"text","text":"hi"}')
    await sock.wait_for("turn_end")
    assert sock.audio
    # no fallback => error event, session survives
    bad2 = MockTTS(first_chunk_ms=1); bad2.fail_next = True
    p.tts = FallbackTTS(bad2, None)
    await sess.handle_text('{"type":"text","text":"again"}')
    err = await sock.wait_for("error")
    assert "failure" in err["message"]
    await sess.handle_text('{"type":"text","text":"third"}')
    await sock.wait_for("turn_end", n=2)
    await sess.close()


async def test_send_failure_marks_session_closed():
    s = mock_settings()
    p = await build_providers(s, warmup=False)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    await sess.handle_text('{"type":"text","text":"hi"}')
    await sock.wait_for("turn_start")
    sock.closed = True  # client vanished
    await asyncio.sleep(0.4)
    assert sess.closed
    await sess.close()


def test_audio_chunk_header_roundtrip():
    frame = pack_chunk(7, 42, 24000, b"\x01\x02\x03\x04")
    assert unpack_chunk(frame) == (7, 42, 24000, b"\x01\x02\x03\x04")
    assert len(frame) == 20
