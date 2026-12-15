"""Disconnect lifecycle regressions.

Root cause covered here: Starlette's test client (and server shutdown) cancel the
WebSocket handler right after queuing ``websocket.disconnect``. The old ``finally``
block awaited ``session.close()`` before unregistering the session; under
cancellation its first await raised, so the session leaked from the registry.

The harness drives the ASGI app directly and reproduces that sequence exactly
(disconnect, then cancel the handler task) with a configurable gap, then waits on
the app's cleanup tasks (no arbitrary sleeps) and inspects the session it created.
"""
from __future__ import annotations

import asyncio
import json

import pytest

import app as app_module
from inference.llm_client import MockLLM
from speech.audio_streamer import unpack_chunk
from tests.conftest import mock_settings


class AsgiClient:
    """Minimal ASGI WebSocket client recording every message with an index."""

    def __init__(self, application) -> None:
        self.app = application
        self.rx: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []
        self._new = asyncio.Event()
        self.task: asyncio.Task | None = None

    async def _send(self, msg: dict) -> None:
        self.sent.append(msg)
        self._new.set()

    async def connect(self) -> None:
        scope = {"type": "websocket", "path": "/ws", "headers": [], "query_string": b"",
                 "client": ("test", 1), "server": ("test", 80), "scheme": "ws", "subprotocols": [],
                 "app": self.app}
        self.task = asyncio.create_task(self.app(scope, self.rx.get, self._send))
        await self.rx.put({"type": "websocket.connect"})
        await self.wait_for("ready")

    def events(self, typ: str | None = None) -> list[dict]:
        out = [json.loads(m["text"]) for m in self.sent if m.get("text")]
        return [e for e in out if typ is None or e["type"] == typ]

    def audio(self) -> list[bytes]:
        return [m["bytes"] for m in self.sent if m.get("bytes")]

    async def wait_for(self, typ: str, n: int = 1, timeout: float = 10.0) -> dict:
        async def loop():
            while len(self.events(typ)) < n:
                self._new.clear()
                await self._new.wait()
            return self.events(typ)[n - 1]
        return await asyncio.wait_for(loop(), timeout)

    async def wait_audio(self, timeout: float = 10.0) -> None:
        async def loop():
            while not self.audio():
                self._new.clear()
                await self._new.wait()
        await asyncio.wait_for(loop(), timeout)

    async def send_text(self, obj: dict) -> None:
        await self.rx.put({"type": "websocket.receive", "text": json.dumps(obj)})

    async def disconnect(self, cancel_after_s: float | None = 0.0) -> int:
        """Queue a disconnect, then (like Starlette's TestClient) cancel the handler.
        Returns the number of messages that had been sent at the moment of disconnect."""
        mark = len(self.sent)
        await self.rx.put({"type": "websocket.disconnect", "code": 1000})
        if cancel_after_s is not None:
            if cancel_after_s:
                await asyncio.sleep(cancel_after_s)
            self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            pass
        return mark


@pytest.fixture
def make_app(monkeypatch):
    created = []

    class TrackedSession(app_module.Session):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            created.append(self)

    monkeypatch.setattr(app_module, "Session", TrackedSession)

    def factory(**over):
        application = app_module.create_app(mock_settings(health_interval_s=0, **over))
        return application, created
    return factory


async def drain_cleanups(application) -> None:
    """Deterministic: await the app's own cleanup tasks instead of sleeping."""
    pending = list(application.state.ctx["cleanups"])
    if pending:
        await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 5.0)


def assert_fully_stopped(sess) -> None:
    assert sess.closed
    tasks = [t for turn in sess.turns._turns for t in turn.tasks] + list(sess._bg_tasks)
    assert all(t.done() for t in tasks), [t for t in tasks if not t.done()]
    assert all(turn.token.cancelled or turn.state.value == "done" for turn in sess.turns._turns)
    assert sess.video._task is None


@pytest.mark.parametrize("cancel_after_s", [0.0, 0.001, 0.05, None])
async def test_registry_empty_whenever_handler_is_cancelled(make_app, cancel_after_s):
    """Exact reproduction of the failing integration test, at every race timing."""
    application, created = make_app()
    async with application.router.lifespan_context(application):
        c = AsgiClient(application)
        await c.connect()
        await c.send_text({"type": "text", "text": "a long answer please"})
        await c.wait_for("turn_start")
        await c.disconnect(cancel_after_s)
        assert len(application.state.ctx["sessions"]) == 0  # unregistered synchronously
        await drain_cleanups(application)
        assert_fully_stopped(created[0])


async def test_disconnect_during_llm_generation_stops_generation_and_audio(make_app):
    application, created = make_app()
    async with application.router.lifespan_context(application):
        c = AsgiClient(application)
        await c.connect()
        sess = created[0]
        slow = MockLLM(ttft_ms=10, token_ms=60)  # ~3 s of tokens
        slow.info = sess.p.mock_llm.info
        sess.p.llm.primary = slow
        await c.send_text({"type": "text", "text": "tell me everything"})
        await c.wait_for("assistant_delta")
        turn = sess.turns.current
        mark = await c.disconnect(0.0)
        await drain_cleanups(application)
        assert turn.token.cancelled and all(t.done() for t in turn.tasks)
        assert all(t.cancelled() or t.done() for t in turn.tasks)
        late = c.sent[mark:]
        assert not [m for m in late if m.get("bytes")], "audio sent after disconnect"
        assert not [m for m in late if m.get("text") and '"assistant_delta"' in m["text"]]
        assert_fully_stopped(sess)


async def test_disconnect_during_tts_streaming_leaves_no_stale_audio(make_app):
    application, created = make_app(mock_llm_reply_words=0)
    async with application.router.lifespan_context(application):
        c = AsgiClient(application)
        await c.connect()
        sess = created[0]
        sess.p.mock_tts.speedup = 1.0  # real-time synthesis: TTS still streaming at disconnect
        await c.send_text({"type": "text", "text": "a long answer please"})
        await c.wait_audio()
        turn = sess.turns.current
        mark = await c.disconnect(0.0)
        sent_before = turn.chunks_sent
        await drain_cleanups(application)
        assert not [m for m in c.sent[mark:] if m.get("bytes")]
        assert turn.chunks_sent == sent_before and turn.chunks_after_cancel == 0
        # the old turn cannot resume: its token is cancelled and its tasks are finished
        assert turn.token.cancelled and all(t.done() for t in turn.tasks)
        assert_fully_stopped(sess)


async def test_disconnect_with_concurrent_turns_cancels_all_of_them(make_app):
    """Turn 1 owns a task that is slow to honour cancellation, so it is still running
    when turn 2 starts. Disconnect must stop *both* turns, not only the current one."""
    application, created = make_app(mock_llm_reply_words=0)
    async with application.router.lifespan_context(application):
        c = AsgiClient(application)
        await c.connect()
        sess = created[0]
        sess.p.mock_tts.speedup = 1.0
        seen = []
        orig_new = sess.turns.new_turn
        sess.turns.new_turn = lambda speculative=False: seen.append(orig_new(speculative)) or seen[-1]

        async def stubborn():  # e.g. a provider call that takes a moment to unwind
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                await asyncio.sleep(0.6)
                raise

        await c.send_text({"type": "text", "text": "first long question"})
        await c.wait_audio()
        seen[0].tasks.append(asyncio.ensure_future(stubborn()))
        await c.send_text({"type": "text", "text": "second question"})  # interrupts turn 1
        await c.wait_for("turn_start", n=2)
        assert seen[0] in sess.turns._turns and seen[1] in sess.turns._turns  # both still live
        mark = await c.disconnect(0.0)
        await drain_cleanups(application)
        for t in seen:
            assert t.token.cancelled or t.state.value == "done"
            assert all(x.done() for x in t.tasks), t.id
        assert not [m for m in c.sent[mark:] if m.get("bytes")]
        assert_fully_stopped(sess)


async def test_other_clients_unaffected_by_a_disconnect(make_app):
    application, created = make_app()
    async with application.router.lifespan_context(application):
        a, b = AsgiClient(application), AsgiClient(application)
        await a.connect()
        await b.connect()
        assert len(application.state.ctx["sessions"]) == 2
        await a.send_text({"type": "text", "text": "a long answer please"})
        await a.wait_for("turn_start")
        await b.send_text({"type": "text", "text": "hello from b"})
        await a.disconnect(0.0)
        await drain_cleanups(application)
        assert application.state.ctx["sessions"] == {created[1]}  # only the right one removed
        end = await b.wait_for("turn_end")  # b's turn completes normally
        assert end["metrics"]["ttfab_ms"] > 0 and b.audio()
        await b.send_text({"type": "ping", "t": 1})
        assert (await b.wait_for("pong"))["t"] == 1
        await b.disconnect(None)  # clean disconnect without cancellation
        await drain_cleanups(application)
        assert not application.state.ctx["sessions"]
        assert_fully_stopped(created[1])


async def test_close_is_idempotent_and_rejects_new_input(make_app):
    application, created = make_app()
    async with application.router.lifespan_context(application):
        c = AsgiClient(application)
        await c.connect()
        sess = created[0]
        await c.send_text({"type": "text", "text": "a long answer please"})
        await c.wait_for("turn_start")
        await asyncio.gather(sess.close(), sess.close())  # concurrent
        await sess.close()  # and again afterwards
        assert_fully_stopped(sess)
        n_turns = sess.turns._next_id
        await sess.handle_text(json.dumps({"type": "text", "text": "ignored"}))
        await sess.handle_bytes(b"\x01" + b"\x00" * 1024)
        assert sess.turns._next_id == n_turns  # no new turn after close
        await c.disconnect(0.0)
        await drain_cleanups(application)
        assert not application.state.ctx["sessions"]


async def test_server_shutdown_closes_open_sessions(make_app):
    application, created = make_app()
    async with application.router.lifespan_context(application):
        c = AsgiClient(application)
        await c.connect()
        await c.send_text({"type": "text", "text": "a long answer please"})
        await c.wait_for("turn_start")
    # lifespan exit closed the still-open session and awaited its cleanup
    assert not application.state.ctx["sessions"] and created[0].closed
    assert_fully_stopped(created[0])
    c.task.cancel()
    try:
        await c.task
    except asyncio.CancelledError:
        pass
