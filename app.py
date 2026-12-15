"""FastAPI entry point: serves the browser UI and the real-time WebSocket."""
from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from config import PROJECT_ROOT, Settings, settings, setup_logging
from inference.providers import Providers, build_providers
from diagnostics import LoopLagMonitor, check_python, describe_close, environment_report
from session import Session

log = logging.getLogger("app")
FRONTEND = PROJECT_ROOT / "frontend"


class MetricsStore:
    """In-memory record of live-session metrics, exportable as JSON/CSV."""

    def __init__(self, maxlen: int = 2000) -> None:
        self.records: dict[str, list[dict]] = {}
        self.maxlen = maxlen

    def add(self, kind: str, rec: dict) -> None:
        lst = self.records.setdefault(kind, [])
        lst.append({"ts": round(time.time(), 3), **rec})
        if len(lst) > self.maxlen:
            del lst[0]

    def summary(self) -> dict[str, Any]:
        """Live metrics, split by provenance: mock and real measurements are never pooled."""
        from benchmarks.stats import summarize

        def vals(kind: str, key: str, mock: bool) -> list:
            return [r[key] for r in self.records.get(kind, [])
                    if r.get(key) is not None and bool(r.get("mock")) == mock]

        out: dict[str, Any] = {"turns": len(self.records.get("turn", []))}
        for label, mock in (("real", False), ("mock_or_mixed", True)):
            out[label] = {
                "client_e2e_ms": summarize(vals("client_turn", "client_e2e_ms", mock)),
                "ttfab_from_last_voice_ms": summarize(vals("turn", "ttfab_from_last_voice_ms", mock)),
                "ttfab_after_endpoint_ms": summarize(vals("turn", "ttfab_ms", mock)),
                "client_e2e_interrupt_ms": summarize(vals("client_interrupt", "client_e2e_interrupt_ms", mock)),
                "interrupt_server_total_ms": summarize(vals("interrupt", "server_total_ms", mock)),
                "client_playback_stop_ms": summarize(vals("client_interrupt", "client_stop_ms", mock)),
            }
        return out


def create_app(cfg: Settings | None = None, providers: Providers | None = None) -> FastAPI:
    cfg = cfg or settings
    setup_logging(cfg.log_level)
    store = MetricsStore()
    state: dict[str, Any] = {"providers": providers, "sessions": set(), "cleanups": set(),
                             "disconnects": {}}
    lag = LoopLagMonitor(warn_ms=cfg.loop_lag_warn_ms)
    env = environment_report()

    async def health_monitor() -> None:
        """Periodic provider probes: surfaces outages early and keeps HTTP connections warm."""
        while True:
            try:
                state["provider_health"] = await state["providers"].health()
            except Exception:  # pragma: no cover - never let the monitor die
                log.exception("provider health check failed")
            await asyncio.sleep(max(5.0, cfg.health_interval_s))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("python %s at %s (virtualenv: %s)", env["python"], env["executable"],
                 env["in_virtualenv"])
        if not env["in_virtualenv"]:
            log.warning("not running inside a virtualenv: installed models/packages may not be "
                        "the ones you expect (activate .venv first)")
        if state["providers"] is None:
            state["providers"] = await build_providers(cfg)
        lag.start()
        monitor = asyncio.create_task(health_monitor()) if cfg.health_interval_s > 0 else None
        yield
        if monitor:
            monitor.cancel()
        await lag.stop()
        for sess in list(state["sessions"]):
            sess.begin_close("server_shutdown")
            state["cleanups"].add(asyncio.ensure_future(sess.close("server_shutdown")))
        state["sessions"].clear()
        if state["cleanups"]:
            await asyncio.gather(*list(state["cleanups"]), return_exceptions=True)

    app = FastAPI(title="Real-Time Multimodal Voice Agent", lifespan=lifespan)
    app.state.metrics = store
    app.state.ctx = state

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(FRONTEND / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> PlainTextResponse:
        return PlainTextResponse("", status_code=204)

    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @app.get("/api/health")
    async def health() -> dict:
        p: Providers = state["providers"]
        return {"status": "ok", "sessions": len(state["sessions"]),
                "provider_health": state.get("provider_health"),
                "providers": p.describe() if p else None, "mock": p.any_mock if p else None,
                "event_loop": lag.as_dict(), "disconnects": state["disconnects"],
                "environment": env}

    @app.get("/api/providers/health")
    async def providers_health(refresh: bool = False) -> dict:
        if refresh or "provider_health" not in state:
            state["provider_health"] = await state["providers"].health()
        return state["provider_health"]

    @app.get("/api/config")
    async def config() -> dict:
        return cfg.public_dict()

    @app.get("/api/metrics")
    async def metrics() -> JSONResponse:
        return JSONResponse({"summary": store.summary(), "records": store.records})

    @app.get("/api/metrics.csv")
    async def metrics_csv() -> PlainTextResponse:
        rows = [{"kind": k, **{kk: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                               for kk, v in r.items()}}
                for k, lst in store.records.items() for r in lst]
        buf = io.StringIO()
        if rows:
            keys = sorted({k for r in rows for k in r})
            w = csv.DictWriter(buf, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        return PlainTextResponse(buf.getvalue(), media_type="text/csv")

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        session = Session(cfg, state["providers"], ws.send_text, ws.send_bytes, store.add)
        state["sessions"].add(session)
        log.info("client connected (%d active)", len(state["sessions"]))
        # Inbound messages are queued by this loop and processed by a worker task, so
        # the socket keeps being read (and keepalive pongs handled) even while a
        # message's processing waits on something slow.
        inbox: asyncio.Queue = asyncio.Queue()
        close_info: dict[str, Any] = {"code": None, "reason": None, "by": None}

        async def worker() -> None:
            warned_t = 0.0
            while True:
                kind, payload, t_recv = await inbox.get()
                waited = time.perf_counter() - t_recv
                session.note_inbound_wait(waited, inbox.qsize())
                if waited > cfg.ws_backlog_warn_s and time.perf_counter() - warned_t > 5.0:
                    warned_t = time.perf_counter()
                    log.warning("inbound WebSocket backlog: messages wait %.1f s (%d queued); "
                                "processing is slower than real time", waited, inbox.qsize())
                try:
                    if kind == "b":
                        await session.handle_bytes(payload)
                    else:
                        await session.handle_text(payload)
                except asyncio.CancelledError:
                    raise
                except Exception:  # one bad message must not end the session
                    log.exception("error while handling a %s message",
                                  "binary" if kind == "b" else "text")

        worker_task: asyncio.Task | None = None
        try:
            await session.start()
            worker_task = asyncio.create_task(worker(), name="ws-worker")
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    close_info.update(code=msg.get("code"), reason=msg.get("reason"), by="client")
                    break
                if msg.get("bytes") is not None:
                    inbox.put_nowait(("b", msg["bytes"], time.perf_counter()))
                elif msg.get("text") is not None:
                    inbox.put_nowait(("t", msg["text"], time.perf_counter()))
        except WebSocketDisconnect as exc:
            close_info.update(code=exc.code, reason=getattr(exc, "reason", None), by="client")
        except Exception:
            log.exception("websocket session error")
        finally:
            # Unregister and gate synchronously first: the handler may already be cancelled
            # (Starlette's test client and server shutdown cancel it right after the
            # disconnect), and with anyio every await in this block would then raise.
            # Previously close() ran first and its first await aborted the block, so the
            # session was never removed from the registry.
            session.begin_close()
            if worker_task is not None:
                worker_task.cancel()
            state["sessions"].discard(session)
            code = close_info["code"]
            state["disconnects"][str(code)] = state["disconnects"].get(str(code), 0) + 1
            (log.warning if code not in (1000, 1001, None) else log.info)(
                "websocket closed: code=%s (%s) reason=%r unprocessed_messages=%d",
                code, describe_close(code), close_info["reason"] or "", inbox.qsize())
            cleanup = asyncio.ensure_future(session.close())
            state["cleanups"].add(cleanup)
            cleanup.add_done_callback(state["cleanups"].discard)
            cleanup.add_done_callback(
                lambda _t: log.info("client disconnected; stats=%s", session.stats()))
            await asyncio.shield(cleanup)  # a cancelled handler cannot abort the cleanup

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    check_python()
    uvicorn.run("app:app", host=settings.host, port=settings.port, log_level=settings.log_level.lower(),
                ws_ping_interval=settings.ws_ping_interval_s, ws_ping_timeout=settings.ws_ping_timeout_s)
