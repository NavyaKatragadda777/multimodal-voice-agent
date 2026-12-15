"""WebSocket transport regressions (real uvicorn + real websockets client).

Root cause reproduced here: the endpoint used to process each message inline
(``await session.handle_bytes(...)`` inside the receive loop). While one message's
processing was slow, nothing read the socket; the websockets library stopped
handling keepalive pongs and uvicorn closed the connection with 1011 "keepalive
ping timeout" without logging any error, so the browser showed only
"connection lost, reconnecting...".
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import pytest
import uvicorn
import websockets

import app as app_module
from tests.conftest import mock_settings

STALL_S = 3.0


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Server:
    def __init__(self, application, ping_interval: float, ping_timeout: float) -> None:
        self.port = _free_port()
        self.server = uvicorn.Server(uvicorn.Config(application, host="127.0.0.1", port=self.port,
                                                    log_level="warning", ws_ping_interval=ping_interval,
                                                    ws_ping_timeout=ping_timeout, lifespan="on"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        t0 = time.time()
        while not self.server.started:
            assert time.time() - t0 < 20, "server did not start"
            time.sleep(0.05)
        return self

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(10)


@pytest.fixture
def stalling_app(monkeypatch):
    """App whose Session stalls once for STALL_S while handling an audio message,
    standing in for any slow await on the message path."""
    stalled = {"n": 0}

    class StallingSession(app_module.Session):
        async def handle_bytes(self, data: bytes) -> None:
            if stalled["n"] == 0 and data[:1] == b"\x01":
                stalled["n"] += 1
                await asyncio.sleep(STALL_S)
            await super().handle_bytes(data)

    monkeypatch.setattr(app_module, "Session", StallingSession)
    return app_module.create_app(mock_settings(health_interval_s=0)), stalled


async def _stream_audio(port: int, seconds: float) -> dict:
    out = {"pongs": 0, "closed": None, "ready": False}
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", ping_interval=None) as c:
        t0 = time.time()
        chunk = b"\x01" + b"\0" * 1024  # 32 ms of 16 kHz silence

        async def reader():
            async for m in c:
                if isinstance(m, str):
                    t = json.loads(m).get("type")
                    out["ready"] |= t == "ready"
                    out["pongs"] += t == "pong"
        rt = asyncio.create_task(reader())
        try:
            while time.time() - t0 < seconds:
                await c.send(chunk)
                await c.send(json.dumps({"type": "ping", "t": 0}))
                await asyncio.sleep(0.032)
        except websockets.ConnectionClosed as exc:
            out["closed"] = exc.rcvd.code if exc.rcvd else -1
        rt.cancel()
    return out


def test_slow_message_processing_does_not_drop_the_websocket(stalling_app):
    application, stalled = stalling_app
    # keepalive tighter than the stall: inline processing would get 1011 here
    with Server(application, ping_interval=0.5, ping_timeout=1.0) as srv:
        res = asyncio.run(_stream_audio(srv.port, STALL_S + 2.0))
        health = application.state.ctx
    assert stalled["n"] == 1
    assert res["closed"] is None, f"connection closed with code {res['closed']}"
    assert res["ready"] and res["pongs"] > 0  # the session kept working after the stall
    assert not health["sessions"]


def test_close_code_is_recorded(stalling_app):
    application, _ = stalling_app
    with Server(application, ping_interval=20, ping_timeout=20) as srv:
        async def go():
            async with websockets.connect(f"ws://127.0.0.1:{srv.port}/ws") as c:
                await c.recv()  # ready
                await c.close(code=4001, reason="test")
        asyncio.run(go())
        t0 = time.time()
        while "4001" not in application.state.ctx["disconnects"] and time.time() - t0 < 5:
            time.sleep(0.05)
    assert application.state.ctx["disconnects"].get("4001") == 1
