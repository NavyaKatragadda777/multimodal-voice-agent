"""Multimodal orchestration: turn-aligned frames, both modalities reach the LLM,
ASR overlaps visual-context retrieval."""
from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from benchmarks.fixtures import scene_image, silence, synth_speech
from inference.providers import build_providers
from session import Session
from tests.conftest import FakeSocket, mock_settings, needs_espeak
from tests.fake_servers import FakeServer
from vision.frame_filter import FrameFilter, FrameFilterConfig, VisualBuffer
from vision.visual_context import VisualContextManager


@pytest.fixture(scope="module")
def server():
    with FakeServer() as srv:
        yield srv


def filled_filter(times):
    ff = FrameFilter(FrameFilterConfig(sample_fps=0, keepalive_s=100, max_keep_rate=0), VisualBuffer(16))
    for i, t in enumerate(times):
        ff.process(scene_image(i, 0), t)  # every frame a new scene => all kept
    return ff


def test_select_frames_prefers_turn_window():
    ff = filled_filter([0.0, 1.0, 2.0, 5.0, 5.5, 9.0, 10.0])
    sel = ff.buffer.select_frames(2, t_start=5.2, t_end=6.0, pre_s=0.5)
    assert {f.t for f in sel} <= {5.0, 5.5} and len(sel) == 2
    assert ff.buffer.select_frames(2)[-1].t == 10.0  # no window: latest
    sel = ff.buffer.select_frames(2, t_start=7.0, t_end=8.0, pre_s=0.5)
    assert [f.t for f in sel] == [5.5]  # nothing in window: nearest earlier frame


async def test_stale_caption_flagged_when_scene_changed_before_turn():
    from inference.vlm_client import MockVLM
    ff = filled_filter([0.0])
    mgr = VisualContextManager(ff, MockVLM())
    mgr._schedule()
    await mgr._inflight  # caption made from the t=0 frame
    ff.process(scene_image(5, 0), 10.0)  # new scene appears; no fresh caption yet
    ctx = await mgr.get_context(0, t_start=10.0, t_end=11.0)
    assert ctx.caption_stale and "may be outdated" in ctx.prompt_text()
    assert [f.t for f in ctx.frames] == [10.0]
    fresh = await mgr.get_context(0, t_start=0.5, t_end=1.0)
    assert not fresh.caption_stale


async def _session(server, **over):
    s = mock_settings(llm_provider="openai_compat", llm_base_url=server.url + "/v1", llm_model="ok",
                      vlm_provider="openai_compat", vlm_base_url=server.url + "/v1", vlm_model="ok", **over)
    p = await build_providers(s, warmup=False)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    return sess, sock, p


async def test_llm_receives_transcript_and_visual_context(server):
    sess, sock, p = await _session(server)
    sess.video.push(scene_image(1, 0))  # real ingestion path: filter -> background caption
    await asyncio.sleep(0.4)
    await sess.handle_text('{"type":"text","text":"Tell me about my day"}')
    await sock.wait_for("turn_end", timeout=10)
    req = [r for r in server.rec.requests if r["path"] == "chat" and r["body"].get("stream")][-1]
    last = req["body"]["messages"][-1]["content"]
    assert "User said: \"Tell me about my day\"" in last and "Visual context:" in last
    assert "saw 1 jpeg images" in last  # the caption produced from the real frame
    await sess.close()


async def test_vision_llm_gets_turn_frames_for_visual_question(server):
    sess, sock, p = await _session(server, llm_vision=True)
    now = time.perf_counter()
    sess.filter.process(scene_image(1, 0), now - 30.0)  # long before the question
    sess.filter.process(scene_image(4, 0), now - 0.5)  # while the user is asking
    await sess.handle_text('{"type":"text","text":"What is the person holding?"}')
    m = (await sock.wait_for("turn_end", timeout=10))["metrics"]
    assert m["images_to_llm"] and all(-1.5 <= f["t_rel_s"] <= 2.5 for f in m["frames_used"]), m["frames_used"]
    req = [r for r in server.rec.requests if r["path"] == "chat" and r["body"].get("stream")][-1]
    parts = req["body"]["messages"][-1]["content"]
    assert isinstance(parts, list) and parts[0]["type"] == "text" and "User said" in parts[0]["text"]
    assert sum(p_["type"] == "image_url" for p_ in parts) == 1  # only the in-window frame
    await sess.close()


@needs_espeak
async def test_voice_turn_uses_frames_captured_during_the_utterance():
    from tests.test_endpointing import feed_ts
    s = mock_settings(vlm_provider="mock", llm_vision=False)
    p = await build_providers(s, warmup=False)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    sess.filter.process(scene_image(0, 0), time.perf_counter() - 20)  # old scene
    speech = synth_speech("What can you see right now?")

    async def camera():  # a new scene shows up while the user is talking
        await asyncio.sleep(0.6)
        sess.filter.process(scene_image(3, 0), time.perf_counter())

    await asyncio.gather(feed_ts(sess, np.concatenate([silence(0.3), speech, silence(0.9)])), camera())
    m = (await sock.wait_for("turn_end", timeout=10))["metrics"]
    assert m["frames_used"] and all(f["t_rel_s"] >= -1.0 for f in m["frames_used"]), m["frames_used"]
    await sess.close()


async def test_asr_and_visual_context_overlap():
    """ASR (120 ms) and an in-flight caption wait (≤150 ms) run concurrently, not in series."""
    s = mock_settings(vlm_provider="mock", mock_asr_ms=120, mock_vlm_ms=300)
    p = await build_providers(s, warmup=False)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    sess.filter.process(scene_image(0, 0), time.perf_counter())
    sess.visual._schedule()  # caption in flight: get_context will wait up to 150 ms
    turn = sess._start_turn(np.zeros(16000, np.float32), None, None, "voice")
    m = (await sock.wait_for("turn_end", timeout=10))["metrics"]
    assert m["asr_ms"] >= 115 and m["vision_wait_ms"] >= 100
    elapsed = sess.timings[turn.id]._marks["asr_end"] - sess.timings[turn.id]._marks["asr_start"]
    assert elapsed * 1000 < m["asr_ms"] + m["vision_wait_ms"] - 60, (elapsed, m["asr_ms"], m["vision_wait_ms"])
    await sess.close()
