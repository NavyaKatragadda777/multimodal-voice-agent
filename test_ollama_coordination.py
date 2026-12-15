"""LLM/VLM sharing one Ollama model slot (the configuration that produced 20-30 s
first-token times and ReadTimeouts on the 8 GB Mac).

The fake Ollama (tests/fake_ollama.py) serves one request per model at a time,
sends nothing while a request is queued, and cannot interrupt image prefill.
"""
from __future__ import annotations

import asyncio
import json
import time

import pytest

from benchmarks.fixtures import scene_image
from inference.providers import build_providers, vlm_shares_llm_server
from session import Session, background_captions
from tests.conftest import FakeSocket, mock_settings
from tests.fake_ollama import Costs, FakeOllama
from vision.frame_filter import FrameFilter
from vision.visual_context import VisualContextManager

MODEL = "qwen2.5vl:3b"


def ollama_settings(url: str, **over):
    base = dict(llm_provider="ollama", llm_base_url=url, llm_model=MODEL, llm_vision=True,
                vlm_provider="ollama", vlm_base_url=url, vlm_model=MODEL, health_interval_s=0)
    base.update(over)
    return mock_settings(**base)


async def make_session(fo: FakeOllama, **over):
    s = ollama_settings(fo.url, **over)
    p = await build_providers(s, warmup=False)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    return sess, sock, p


async def run_camera(sess: Session, stop: asyncio.Event, period: float = 0.2) -> None:
    i = 0
    while not stop.is_set():
        sess.video.push(scene_image(i % 6, 0, seed=i))
        i += 1
        await asyncio.sleep(period)


async def ask(sess: Session, sock: FakeSocket, text: str, timeout: float = 20.0) -> dict:
    n = len(sock.of("turn_end")) + len(sock.of("error"))
    await sess.handle_text(json.dumps({"type": "text", "text": text}))
    t0 = time.time()
    while len(sock.of("turn_end")) + len(sock.of("error")) <= n:
        assert time.time() - t0 < timeout, "turn did not finish"
        await asyncio.sleep(0.02)
    ends = sock.of("turn_end")
    if ends and ends[-1]["turn_id"] == sess.turns.current.id and "metrics" in ends[-1]:
        return ends[-1]["metrics"]
    return {"error": sock.of("error")[-1]}


async def finish_turn(sess: Session) -> None:
    if sess.turns.assistant_active:
        await sess.interrupt("next")


# ------------------------------------------------------------------ detection
def test_shared_server_detection():
    class Info:
        def __init__(self, name, mock=False):
            self.name, self.mock = name, mock

    class P:
        def __init__(self, name, url, mock=False):
            self.info, self.base_url = Info(name, mock), url

    s = mock_settings()
    assert vlm_shares_llm_server(s, P("ollama", "http://localhost:11434"), P("ollama", "http://127.0.0.1:11434"))
    assert not vlm_shares_llm_server(s, P("ollama", "http://localhost:11434"), P("ollama", "http://10.0.0.5:11434"))
    assert not vlm_shares_llm_server(s, P("ollama", "http://localhost:11434"), P("ollama", "http://localhost:11435"))
    # batching servers are not assumed to serialise requests ...
    assert not vlm_shares_llm_server(s, P("openai_compat", "http://h:8000/v1"), P("openai_compat", "http://h:8000/v1"))
    # ... but can opt in, and auto-detection can be switched off
    assert vlm_shares_llm_server(mock_settings(vlm_shared_with_llm="true"),
                                 P("openai_compat", "http://h:8000/v1"), P("openai_compat", "http://h:9000/v1"))
    assert not vlm_shares_llm_server(mock_settings(vlm_shared_with_llm="false"),
                                     P("ollama", "http://localhost:11434"), P("ollama", "http://localhost:11434"))
    assert not vlm_shares_llm_server(s, P("ollama", "http://localhost:11434"), None)


# ------------------------------------------------------- the reported failure
async def test_vision_llm_on_shared_server_never_queues_text_turns_behind_captions():
    with FakeOllama(Costs(image_s=0.6, prefill_s=0.1, token_s=0.01)) as fo:
        sess, sock, p = await make_session(fo)
        assert p.vlm_shared_with_llm and not background_captions(sess.s, p)
        stop = asyncio.Event()
        cam = asyncio.create_task(run_camera(sess, stop))
        await asyncio.sleep(1.5)
        m1 = await ask(sess, sock, "Tell me a fun fact.")
        await finish_turn(sess)
        m2 = await ask(sess, sock, "What am I holding?")
        await finish_turn(sess)
        stop.set()
        await cam
        await sess.close()
    chats = fo.chats("chat_stream")
    assert not fo.chats("chat_once"), "no background captions when the LLM itself can see"
    assert all(r.queued_s < 0.2 for r in chats), [r.queued_s for r in chats]
    assert not m1["images_to_llm"] and m1["llm_ttft_ms"] < 1500
    assert m2["visual_question"] and m2["images_to_llm"]
    assert chats[-1].images == 1  # one frame, not FRAME_MAX_FOR_VLM


async def test_text_only_llm_captions_yield_to_the_conversation():
    with FakeOllama(Costs(image_s=0.4, prefill_s=0.1, token_s=0.01)) as fo:
        sess, sock, p = await make_session(fo, llm_vision=False)
        assert p.vlm_shared_with_llm and background_captions(sess.s, p)
        stop = asyncio.Event()
        cam = asyncio.create_task(run_camera(sess, stop))
        await asyncio.sleep(2.0)  # an initial caption is allowed while nobody talks
        assert fo.chats("chat_once")
        waits = []
        for q in ["One fact please.", "Two plus two?", "Say hello."]:
            await ask(sess, sock, q)
            await finish_turn(sess)
            await asyncio.sleep(0.5)  # user answers quickly: no caption should slip in
        stop.set()
        await cam
        stats = sess.visual.stats()
        await sess.close()
    waits = [r.queued_s for r in fo.chats("chat_stream")]
    assert all(w < 0.2 for w in waits[1:]), waits
    assert stats["deferred"] > 0


async def test_turn_start_preempts_inflight_caption():
    with FakeOllama(Costs(image_s=1.5, prefill_s=0.1, token_s=0.01)) as fo:
        sess, sock, p = await make_session(fo, llm_vision=False)
        sess.video.push(scene_image(0, 0))
        t0 = time.time()
        while sess.visual._inflight is None and time.time() - t0 < 3:
            await asyncio.sleep(0.02)
        inflight = sess.visual._inflight
        assert inflight is not None and not inflight.done()
        m = await ask(sess, sock, "Hello there.")
        await sess.close()
    assert inflight.cancelled() and sess.visual.captions_preempted == 1 and m["caption_preempted"]


# ------------------------------------------------------- first-token deadline
async def test_first_token_deadline_gives_status_events_and_recoverable_error():
    with FakeOllama(Costs(image_s=0.0, prefill_s=2.5, token_s=0.01)) as fo:
        sess, sock, p = await make_session(fo, vlm_provider="none", llm_first_token_timeout_s=1.0,
                                           llm_status_interval_s=0.3)
        t0 = time.perf_counter()
        res = await ask(sess, sock, "Are you there?")
        elapsed = time.perf_counter() - t0
        assert "error" in res
        err = res["error"]
        assert err["recoverable"] and err["stage"] == "llm_first_token"
        assert "did not start answering within 1 s" in err["message"]
        assert elapsed < 2.0  # the deadline, not the 35 s HTTP read timeout
        status = [m for m in sock.of("status") if m["turn_id"] == err["turn_id"]]
        assert len(status) >= 2 and status[-1]["stage"] == "waiting_for_llm"
        assert status[-1]["elapsed_ms"] <= status[-1]["deadline_ms"] + 50
        # the abandoned request was closed, and the next turn works once the server is free
        await asyncio.sleep(2.0)
        sess.s.llm_first_token_timeout_s = 10.0
        ok = await ask(sess, sock, "And now?")
        await sess.close()
    assert ok.get("llm_ttft_ms") is not None
    assert fo.chats("chat_stream")[0].disconnected


# -------------------------------------------------- errors, backoff, recovery
class FlakyVLM:
    class info:
        label, name, mock, remote = "flaky", "flaky", False, False

    def __init__(self, fail: int):
        self.fail, self.calls = fail, 0

    async def describe(self, frames):
        self.calls += 1
        if self.calls <= self.fail:
            raise RuntimeError("timeout (ReadTimeout)")
        return "a desk"


async def test_caption_errors_back_off_then_recover():
    ff = FrameFilter()
    ff.process(scene_image(0, 0), 0.0)
    vlm = FlakyVLM(fail=3)
    mgr = VisualContextManager(ff, vlm, min_interval_s=0.0, max_error_streak=3)
    for _ in range(3):
        mgr._schedule()
        await mgr._inflight
    assert not mgr.available and "retrying in" in mgr.status
    mgr._schedule()  # inside the backoff window: no request
    assert vlm.calls == 3
    mgr._retry_at = 0.0  # backoff elapsed
    mgr._schedule()
    await mgr._inflight
    assert mgr.available and mgr.error_streak == 0 and (await mgr.get_context(0)).caption == "a desk"


async def test_shared_mode_defers_captions_while_busy_and_after_activity():
    ff = FrameFilter()
    ff.process(scene_image(0, 0), 0.0)
    vlm = FlakyVLM(fail=0)
    busy = {"v": True}
    mgr = VisualContextManager(ff, vlm, min_interval_s=0.2, shared_with_llm=True, busy=lambda: busy["v"])
    mgr._schedule()
    assert mgr._inflight is None and mgr.captions_deferred == 1
    busy["v"] = False
    mgr._schedule()  # conversation just ended: wait for the quiet period
    assert mgr._inflight is None
    await asyncio.sleep(mgr.quiet_s() + 0.05)
    mgr._schedule()
    await mgr._inflight
    assert vlm.calls == 1
    mgr.refresh()  # no speculative caption on a shared server
    assert mgr._inflight.done()
