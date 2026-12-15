"""TTFAB benchmark.

Two modes of measurement:

* in-process (default): drives a real Session with real speech audio
  (espeak-ng) through real Silero VAD endpointing. TTFAB is measured on the
  server clock from the VAD speech_end decision to the first audio chunk
  handed to the socket. Excludes network and browser playback.
* --ws URL: talks to a running server over a real WebSocket in real time and
  also measures client-observed latency (last voiced audio sent -> first
  audio byte received), i.e. end-to-end minus browser playback buffering.

Every row is tagged with the providers used. If any component is a mock, the
whole result set is labelled MOCK and must not be read as model performance.

    python -m benchmarks.latency_test --iterations 20 --mode mock
    python -m benchmarks.latency_test --iterations 20 --mode configured
    python -m benchmarks.latency_test --ws ws://localhost:8000/ws --iterations 10
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import numpy as np

from benchmarks.harness import (bench_settings, feed, make_session, provider_labels,
                                utterance)
from benchmarks.stats import summarize, write_results
from benchmarks.fixtures import chunks, to_pcm16
from config import settings as default_settings
from inference.providers import build_providers

FIELDS = ["ttfab_from_last_voice_ms", "ttfab_ms", "endpoint_ms", "first_phrase_ms", "asr_ms",
          "vision_wait_ms", "llm_ttft_ms", "tts_first_byte_ms", "remote_ms", "local_ms", "total_ms"]


def classify(providers_used: dict) -> str:
    """REAL only if every provider that produced the turn is real; MOCK if all are mock."""
    vals = [v for k, v in providers_used.items() if k in ("asr", "llm", "tts", "vlm") and v]
    if not vals:
        return "UNKNOWN"
    mocks = ["[MOCK]" in v or "FALLBACK" in v for v in vals]
    return "MOCK" if all(mocks) else ("MIXED" if any(mocks) else "REAL")


def summarise_rows(rows: list[dict], extra: dict) -> dict:
    ok = [r for r in rows if r.get("success")]
    classes = sorted({r["class"] for r in ok})
    summary = {**extra, "iterations": len(rows), "successful": len(ok), "classes": classes,
               **{f: summarize(r[f] for r in ok) for f in FIELDS + ["client_e2e_ms"] if
                  any(r.get(f) is not None for r in ok)}}
    vals = [r["ttfab_from_last_voice_ms"] for r in ok if r.get("ttfab_from_last_voice_ms") is not None]
    if vals:
        summary["pct_below_500ms_from_last_voice"] = round(100 * float(np.mean([v < 500 for v in vals])), 1)
    if classes != ["REAL"]:
        summary["WARNING"] = ("Not an all-real run (classes=%s). MOCK components produce simulated "
                              "timings that are NOT real model performance." % classes)
    return summary


async def run_inprocess(mode: str, iterations: int, realtime: bool, concurrency: int,
                        speculative: bool, endpoint_mode: str) -> tuple[list, dict]:
    s = bench_settings(mode)
    s.speculative_turns = speculative
    s.endpoint_mode = endpoint_mode
    p = await build_providers(s)
    rows: list[dict] = []

    async def worker(wid: int, n: int) -> None:
        sess, sink = await make_session(s, p)
        done = 0
        for i in range(n):
            if p.asr is not None and p.asr.primary is p.mock_asr:
                p.mock_asr.script.append(f"benchmark question {i}")
            await feed(sess, utterance(i + wid), realtime)
            row = {"iteration": len(rows), "worker": wid, "success": False}
            try:
                end = await sink.wait("turn_end", done + 1, timeout=60)
                done += 1
                m = end.get("metrics") or {}
                row.update({"success": m.get("ttfab_ms") is not None, **{f: m.get(f) for f in FIELDS},
                            "speculative": m.get("speculative"), "utterance_s": m.get("utterance_s"),
                            "chunks_sent": m.get("chunks_sent"), "providers": m.get("providers"),
                            "class": classify(m.get("providers") or {})})
            except asyncio.TimeoutError:
                row["error"] = "no turn_end within 60 s"
                row["class"] = "FAILED"
            rows.append(row)
            if sess.turns.assistant_active:  # skip remaining playback (not measured)
                await sess.interrupt("bench_cleanup")
            await asyncio.sleep(0.3)
        await sess.close()

    per = [iterations // concurrency + (1 if i < iterations % concurrency else 0) for i in range(concurrency)]
    await asyncio.gather(*(worker(w, n) for w, n in enumerate(per) if n))
    summary = summarise_rows(rows, {
        "measurement": ("in-process, real-time audio feed, server clock. ttfab_from_last_voice_ms = "
                        "end of last voiced 32 ms VAD window -> first audio byte handed to the socket "
                        "(includes endpoint wait, ASR, LLM, TTS; excludes network and playback)"),
        "providers_configured": provider_labels(p), "concurrency": concurrency,
        "realtime_feed": realtime, "speculative_turns": speculative, "endpoint_mode": endpoint_mode,
        "endpoint_base_ms": s.vad_min_silence_ms, "speculative_pause_ms": s.speculative_pause_ms})
    return rows, summary


async def run_ws(url: str, iterations: int) -> tuple[list, dict]:
    """Real WebSocket, real-time audio with capture timestamps (this process's clock)."""
    import struct
    import websockets

    rows: list[dict] = []
    async with websockets.connect(url, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        labels = {k: (v["label"] if isinstance(v, dict) else v) for k, v in ready["providers"].items()
                  if k in ("asr", "llm", "vlm", "tts", "device")}
        for i in range(iterations):
            audio = utterance(i)
            state = {"first_audio_ms": None, "last_voiced_client_ms": None, "metrics": None,
                     "turn": None}

            async def reader():
                while True:
                    msg = await ws.recv()
                    now_ms = time.perf_counter() * 1000
                    if isinstance(msg, bytes):
                        if state["first_audio_ms"] is None and state["turn"] is not None:
                            state["first_audio_ms"] = now_ms
                        continue
                    d = json.loads(msg)
                    if d["type"] == "endpoint":
                        state["turn"] = d["turn_id"]
                        state["last_voiced_client_ms"] = d.get("last_voiced_client_ms")
                    elif d["type"] == "turn_end" and d.get("turn_id") == state["turn"]:
                        state["metrics"] = d.get("metrics") or {}
                        return
                    elif d["type"] == "error":
                        state["metrics"] = {"error": d.get("message")}
                        return

            rtask = asyncio.create_task(reader())
            t0 = time.perf_counter()
            for k, c in enumerate(chunks(audio, 32)):
                target = t0 + (k + 1) * 0.032  # pace on an absolute schedule (no drift)
                await asyncio.sleep(max(0.0, target - time.perf_counter()))
                cap_ms = time.perf_counter() * 1000  # capture time of the chunk's last sample
                await ws.send(bytes([0x03]) + struct.pack("<d", cap_ms) + to_pcm16(c))
            try:
                await asyncio.wait_for(rtask, 60)
            except asyncio.TimeoutError:
                rtask.cancel()
            m = state["metrics"] or {}
            e2e = (state["first_audio_ms"] - state["last_voiced_client_ms"]
                   if state["first_audio_ms"] and state["last_voiced_client_ms"] else None)
            rows.append({"iteration": i, "success": e2e is not None, "client_e2e_ms": e2e,
                         **{f: m.get(f) for f in FIELDS}, "providers": m.get("providers"),
                         "class": classify(m.get("providers") or {}), "error": m.get("error")})
            await ws.send(json.dumps({"type": "interrupt"}))  # skip remaining playback
            await asyncio.sleep(0.6)
    summary = summarise_rows(rows, {
        "measurement": ("real WebSocket, real-time timestamped audio. client_e2e_ms = last voiced "
                        "sample (client capture clock) -> first audio byte received by the client "
                        "(includes uplink, endpoint wait, ASR, LLM, TTS, downlink; excludes device "
                        "I/O latency and browser playback scheduling)"),
        "url": url, "providers_configured": labels})
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--mode", choices=["mock", "configured"], default="configured",
                    help="mock: force mock models; configured: providers from .env / auto-detect")
    ap.add_argument("--realtime", action="store_true", default=True)
    ap.add_argument("--no-speculation", action="store_true")
    ap.add_argument("--endpoint", choices=["adaptive", "fixed"], default="adaptive")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--ws", default="", help="benchmark a running server over WebSocket")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=default_settings.metrics_dir)
    a = ap.parse_args()
    if a.ws:
        rows, summary = asyncio.run(run_ws(a.ws, a.iterations))
        base = "latency_ws"
    else:
        rows, summary = asyncio.run(run_inprocess(a.mode, a.iterations, a.realtime, a.concurrency,
                                                  not a.no_speculation, a.endpoint))
        base = "latency"
    cls = summary["classes"]
    label = "real" if cls == ["REAL"] else ("mock" if cls == ["MOCK"] else "mixed")
    name = "_".join(x for x in (base, label, a.tag) if x)
    csv_p, json_p = write_results(a.out, name, rows, summary, stamp=False)
    print(json.dumps({k: v for k, v in summary.items() if "providers" not in k}, indent=2))
    print(f"\nwrote {csv_p}\nwrote {json_p}")


if __name__ == "__main__":
    main()
