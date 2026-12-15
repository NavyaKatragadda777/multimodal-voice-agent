"""Barge-in / interruption latency benchmark (≥ 20 repetitions).

Each iteration: a text turn starts a long answer from the configured LLM
(streamed over HTTP when an endpoint is configured). The benchmark waits until
assistant audio is flowing, then feeds real interrupting speech (espeak-ng) as
timestamped audio in real time through the real Silero VAD.

Server-clock metrics
* detection_ms          start of the first voiced 32 ms window -> barge-in decision
* notify_ms             decision -> interrupt message handed to the socket
* generation_cancel_ms  decision -> LLM stream + TTS + sender tasks cancelled
* server_total_ms       first voiced window -> all tasks cancelled
* stale_chunks          audio frames of the cancelled turn emitted after the interrupt message
* llm_stream_closed     the LLM HTTP server observed the disconnect (simulator only)

Browser playback stop and true end-to-end interruption (onset capture -> playback
stopped) need a browser: see ``benchmarks/browser_benchmark.py``.

    python -m benchmarks.interruption_test --iterations 20                 # configured providers
    python -m benchmarks.interruption_test --iterations 20 --mode mock
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random

import httpx
import numpy as np

from benchmarks.fixtures import silence, synth_speech
from benchmarks.harness import bench_settings, feed, make_session, provider_labels
from benchmarks.latency_test import classify
from benchmarks.stats import summarize, write_results
from config import settings as default_settings
from inference.providers import build_providers
from speech.audio_streamer import unpack_chunk

PHRASES = ["Wait, stop.", "Hold on a second.", "No, that's not what I meant.", "Excuse me."]
FIELDS = ["detection_ms", "notify_ms", "generation_cancel_ms", "server_total_ms"]


async def llm_disconnects(url: str) -> int | None:
    if not url:
        return None
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            return (await c.get(url)).json()["disconnects"]
    except Exception:
        return None


async def run(mode: str, iterations: int, seed: int, stats_url: str) -> tuple[list, dict]:
    rng = random.Random(seed)
    s = bench_settings(mode)
    s.mock_llm_token_ms = max(s.mock_llm_token_ms, 25)
    p = await build_providers(s)
    p.mock_tts.speedup = 1.0
    rows = []
    sess, sink = await make_session(s, p)
    for i in range(iterations):
        n_int = sink.count("interrupt_metrics")
        n_first = sink.count("first_audio")
        disc0 = await llm_disconnects(stats_url)
        await sess.handle_text(json.dumps({"type": "text", "text": "Please tell me a long story."}))
        row = {"iteration": i, "success": False}
        try:
            await sink.wait("first_audio", n_first + 1, timeout=30)
            turn_id = sess.turns.current.id
            gen_running = not all(t.done() for t in sess.turns.current.tasks[1:])
            await asyncio.sleep(rng.uniform(0.05, 0.4))
            speech = np.concatenate([synth_speech(PHRASES[i % len(PHRASES)]), silence(0.7, seed=i)])
            await feed(sess, speech, realtime=True)
            await sink.wait("interrupt_metrics", n_int + 1, timeout=10)
            m = [e for e in sink.events if e["type"] == "interrupt_metrics"][n_int]
            idx = next(k for k, e in enumerate(sink.events)
                       if e["type"] == "interrupt" and e["turn_id"] == turn_id)
            await asyncio.sleep(0.3)
            stale = sum(1 for n_ev, b in sink.audio if n_ev > idx and unpack_chunk(b)[0] == turn_id)
            disc1 = await llm_disconnects(stats_url)
            prov = sess.timings[turn_id].providers
            row.update({"success": True, "interrupted_turn": turn_id, "reason": m["reason"],
                        "was_speaking": m["was_speaking"], "generation_still_running": gen_running,
                        **{f: m.get(f) for f in FIELDS}, "stale_chunks": stale,
                        "in_flight_at_cancel": m.get("chunks_after_cancel"),
                        "llm_stream_closed": None if disc0 is None or disc1 is None else disc1 > disc0,
                        "providers": prov, "class": classify(prov)})
        except asyncio.TimeoutError as exc:
            row.update({"error": f"timeout: {exc}", "class": "FAILED"})
        rows.append(row)
        await asyncio.sleep(0.2)
        await sess.turns.discard_speculative()
        if sess.turns.assistant_active:
            await sess.interrupt("bench_cleanup")
        await asyncio.sleep(0.3)
    await sess.close()
    ok = [r for r in rows if r["success"]]
    classes = sorted({r["class"] for r in ok})
    summary = {"measurement": "server clock; real Silero VAD on espeak-ng speech fed in real time",
               "providers_configured": provider_labels(p), "classes": classes,
               "iterations": len(rows), "successful": len(ok),
               "barge_in_min_speech_ms": s.barge_in_min_speech_ms,
               **{f: summarize(r[f] for r in ok) for f in FIELDS},
               "interrupted_while_generating_pct": round(100 * np.mean([r["generation_still_running"] for r in ok]), 1) if ok else None,
               "stale_chunks_total": sum(r["stale_chunks"] for r in ok),
               "llm_stream_closed_pct": round(100 * np.mean([bool(r["llm_stream_closed"]) for r in ok]), 1)
               if ok and ok[0].get("llm_stream_closed") is not None else None,
               "server_total_below_150ms_pct": round(100 * np.mean([r["server_total_ms"] < 150 for r in ok]), 1) if ok else None,
               "note": "Browser playback stop / e2e interruption: benchmarks/browser_benchmark.py."}
    if classes != ["REAL"]:
        summary["WARNING"] = f"Not an all-real run (classes={classes})."
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--mode", choices=["mock", "configured"], default="configured")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm-stats-url", default="", help="fake_llm_server /stats URL (disconnect check)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=default_settings.metrics_dir)
    a = ap.parse_args()
    rows, summary = asyncio.run(run(a.mode, a.iterations, a.seed, a.llm_stats_url))
    cls = summary["classes"]
    label = "real" if cls == ["REAL"] else ("mock" if cls == ["MOCK"] else "mixed")
    name = "_".join(x for x in ("interruption", label, a.tag) if x)
    csv_p, json_p = write_results(a.out, name, rows, summary)
    print(json.dumps({k: v for k, v in summary.items() if "providers" not in k}, indent=2))
    print(f"\nwrote {csv_p}\nwrote {json_p}")


if __name__ == "__main__":
    main()
