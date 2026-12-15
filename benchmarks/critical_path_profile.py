"""Critical-path profiler: per-stage timeline of each voice turn, measured from
the last voiced audio, plus asyncio event-loop lag (blocking detection).

    python -m benchmarks.critical_path_profile --iterations 12
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict

import numpy as np

from benchmarks.harness import bench_settings, feed, make_session, utterance
from benchmarks.latency_test import classify
from benchmarks.stats import summarize, write_results
from config import settings as default_settings
from inference.providers import build_providers


class LoopLag:
    """Samples how late a 5 ms timer fires: lag >> 0 means something blocked the loop."""

    def __init__(self, period_s: float = 0.005) -> None:
        self.period = period_s
        self.samples: list[float] = []
        self._task = None

    async def _run(self) -> None:
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(self.period)
            self.samples.append((time.perf_counter() - t0 - self.period) * 1000)

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    def stop(self) -> None:
        self._task.cancel()


async def run(mode: str, n: int) -> tuple[list, dict]:
    s = bench_settings(mode)
    p = await build_providers(s)
    sess, sink = await make_session(s, p)
    lag = LoopLag()
    lag.start()
    rows = []
    for i in range(n):
        await feed(sess, utterance(i), realtime=True)
        end = await sink.wait("turn_end", i + 1, timeout=60)
        m = end["metrics"]
        rows.append({"iteration": i, "class": classify(m.get("providers") or {}),
                     "ttfab_from_last_voice_ms": m.get("ttfab_from_last_voice_ms"),
                     "endpoint_ms": m.get("endpoint_ms"), **{f"t_{k}": v for k, v in m["trace"].items()}})
        if sess.turns.assistant_active:
            await sess.interrupt("bench_cleanup")
        await asyncio.sleep(0.3)
    lag.stop()
    await sess.close()
    stages = defaultdict(list)
    for r in rows:
        for k, v in r.items():
            if k.startswith("t_"):
                stages[k[2:]].append(v)
    order = sorted(stages, key=lambda k: np.median(stages[k]))
    summary = {"measurement": "stage timestamps in ms after the end of the last voiced VAD window (server clock)",
               "classes": sorted({r["class"] for r in rows}), "providers": p.labels(),
               "stages_median_ms": {k: round(float(np.median(stages[k])), 1) for k in order},
               "stage_durations_median_ms": {
                   "pause_detect->asr_start": None, },
               "ttfab_from_last_voice_ms": summarize(r["ttfab_from_last_voice_ms"] for r in rows),
               "event_loop_lag_ms": summarize(lag.samples),
               "event_loop_lag_over_10ms": int(sum(x > 10 for x in lag.samples))}
    med = summary["stages_median_ms"]
    pairs = [("turn_start", "asr_end"), ("asr_end", "llm_request"), ("llm_request", "llm_first_token"),
             ("llm_first_token", "first_phrase"), ("first_phrase", "tts_first_byte"),
             ("tts_first_byte", "first_audio_sent"), ("released", "first_audio_sent")]
    summary["stage_durations_median_ms"] = {f"{a}->{b}": round(med[b] - med[a], 1)
                                            for a, b in pairs if a in med and b in med}
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=12)
    ap.add_argument("--mode", choices=["mock", "configured"], default="configured")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=default_settings.metrics_dir)
    a = ap.parse_args()
    rows, summary = asyncio.run(run(a.mode, a.iterations))
    write_results(a.out, "_".join(x for x in ("critical_path", a.tag) if x), rows, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "providers"}, indent=2))


if __name__ == "__main__":
    main()
