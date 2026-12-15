"""Runtime diagnostics: event-loop lag, environment report, WebSocket close codes.

Why this exists: on an 8 GB laptop the local model server, ASR, TTS and the browser
compete for memory and CPU. If the asyncio loop stops running for longer than the
WebSocket keepalive timeout, uvicorn closes the socket with code 1011 ("keepalive
ping timeout") and nothing is logged, which shows up in the browser only as
"connection lost, reconnecting...". The lag monitor makes such stalls visible.
"""
from __future__ import annotations

import asyncio
import importlib
import logging
import platform
import sys
import time
import traceback
import threading
from typing import Optional

log = logging.getLogger("diagnostics")

MIN_PYTHON = (3, 10)

CLOSE_CODES = {
    1000: "normal closure",
    1001: "going away (page closed or reloaded)",
    1005: "no status code (connection closed without a close frame)",
    1006: "abnormal closure (TCP connection dropped, no close frame)",
    1009: "message too big",
    1011: "server error; with uvicorn usually 'keepalive ping timeout': the server did not "
          "read the socket for longer than the ping timeout (event loop blocked or overloaded)",
    1012: "service restart",
    1013: "try again later (server overloaded)",
}


def describe_close(code: Optional[int]) -> str:
    if code is None:
        return "unknown"
    return f"{code} {CLOSE_CODES.get(code, '')}".strip()


class LoopLagMonitor:
    """Measures how late the event loop wakes up from a short sleep, and, while the
    loop is stuck, captures the Python stack of the loop's thread from a watchdog
    thread, so a stall names the code that caused it (a blocking call in a coroutine,
    a slow callback) instead of only its length."""

    def __init__(self, interval_s: float = 0.1, warn_ms: float = 250.0, capture_stacks: bool = True) -> None:
        self.interval_s = interval_s
        self.warn_ms = warn_ms
        self.max_lag_ms = 0.0
        self.last_lag_ms = 0.0
        self.stalls = 0  # lags above warn_ms
        self.worst_recent: list[tuple[float, float]] = []  # (unix time, lag ms)
        self._task: Optional[asyncio.Task] = None
        self.capture_stacks = capture_stacks
        self.blocked_stacks: list[dict] = []  # most recent stalls with the blocking stack
        self._beat = time.perf_counter()
        self._loop_thread: Optional[int] = None
        self._watchdog: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def _watch(self) -> None:
        reported_for = None
        while not self._stop.wait(self.interval_s / 2):
            beat = self._beat
            stuck_ms = (time.perf_counter() - beat) * 1000 - self.interval_s * 1000
            if stuck_ms < self.warn_ms or reported_for == beat or self._loop_thread is None:
                continue
            reported_for = beat
            frame = sys._current_frames().get(self._loop_thread)
            if frame is None:
                continue
            stack = traceback.format_stack(frame, limit=14)
            own = [ln for ln in stack if "site-packages" not in ln and "asyncio" not in ln] or stack
            entry = {"t": round(time.time(), 1), "stuck_ms_when_sampled": round(stuck_ms),
                     "stack": "".join(own[-6:]).rstrip()}
            self.blocked_stacks = (self.blocked_stacks + [entry])[-5:]
            log.warning("event loop blocked for >%.0f ms; it is executing:\n%s", stuck_ms, entry["stack"])

    async def _run(self) -> None:
        while True:
            t0 = time.perf_counter()
            self._beat = t0
            await asyncio.sleep(self.interval_s)
            lag = (time.perf_counter() - t0 - self.interval_s) * 1000
            self.last_lag_ms = lag
            self.max_lag_ms = max(self.max_lag_ms, lag)
            if lag >= self.warn_ms:
                self.stalls += 1
                self.worst_recent = (self.worst_recent + [(round(time.time(), 1), round(lag))])[-10:]
                log.warning("event loop was blocked for %.0f ms (audio/WebSocket processing stalled; "
                            "check CPU/memory pressure, e.g. the model server swapping)", lag)

    def start(self) -> None:
        if self._task is None:
            self._loop_thread = threading.get_ident()
            self._beat = time.perf_counter()
            self._task = asyncio.create_task(self._run(), name="loop-lag-monitor")
            if self.capture_stacks:
                self._stop.clear()
                self._watchdog = threading.Thread(target=self._watch, name="loop-watchdog", daemon=True)
                self._watchdog.start()

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def as_dict(self) -> dict:
        return {"last_lag_ms": round(self.last_lag_ms, 1), "max_lag_ms": round(self.max_lag_ms, 1),
                "stalls_over_warn": self.stalls, "warn_ms": self.warn_ms,
                "recent_stalls": self.worst_recent, "blocked_stacks": self.blocked_stacks}


def _version(mod: str) -> Optional[str]:
    try:
        m = importlib.import_module(mod)
    except Exception:
        return None
    return str(getattr(m, "__version__", "installed"))


def environment_report() -> dict:
    """Interpreter and key package versions: run outside the venv and they show it."""
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "in_virtualenv": in_venv,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {m: _version(m) for m in ("sherpa_onnx", "onnxruntime", "numpy", "httpx",
                                               "fastapi", "uvicorn", "websockets", "faster_whisper")},
    }


def check_python(version: tuple = tuple(sys.version_info[:3])) -> None:
    if tuple(version[:2]) < MIN_PYTHON:
        raise SystemExit(
            f"Python {'.'.join(map(str, version[:3]))} is too old: this project needs "
            f"Python >= {'.'.join(map(str, MIN_PYTHON))}. Activate the project venv first "
            f"(source .venv/bin/activate) and run with its python.")
