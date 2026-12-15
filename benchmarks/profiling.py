"""Resource profiling: CPU, memory and (if present) GPU utilisation while the
pipeline processes concurrent voice turns, plus per-component micro-timings
(Silero VAD per 32 ms window, frame filter per frame, espeak first byte).

    python -m benchmarks.profiling --sessions 4 --turns 3
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import threading
import time

import numpy as np
import psutil

from benchmarks.fixtures import scene_image, silence, synth_speech
from benchmarks.harness import bench_settings, feed, make_session, provider_labels, utterance
from benchmarks.stats import summarize, write_results
from config import settings as default_settings
from inference.providers import build_providers
from ingestion.vad import WINDOW, SileroVAD
from vision.frame_filter import FrameFilter


def gpu_snapshot() -> dict | None:
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=2).stdout.strip().splitlines()[0]
            util, mem = (float(x) for x in out.split(","))
            return {"gpu_util_pct": util, "gpu_mem_mb": mem}
        except Exception:
            return None
    return None


def gpu_info() -> dict:
    info = {"nvidia_smi": bool(shutil.which("nvidia-smi"))}
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["torch_cuda_version"] = torch.version.cuda
    except Exception:
        info["torch"] = None
    try:
        import onnxruntime as ort
        info["onnxruntime_providers"] = ort.get_available_providers()
    except Exception:
        pass
    try:
        import ctranslate2
        info["ctranslate2_cuda_devices"] = ctranslate2.get_cuda_device_count()
    except Exception:
        info["ctranslate2"] = None
    return info


class Sampler(threading.Thread):
    def __init__(self, interval: float = 0.1) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.proc = psutil.Process()
        self.rows: list[dict] = []
        self._stop = threading.Event()

    def run(self) -> None:
        self.proc.cpu_percent(None)
        t0 = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(self.interval)
            row = {"t_s": round(time.perf_counter() - t0, 2),
                   "cpu_pct": self.proc.cpu_percent(None),
                   "rss_mb": round(self.proc.memory_info().rss / 2**20, 1),
                   "system_cpu_pct": psutil.cpu_percent(None)}
            g = gpu_snapshot() if len(self.rows) % 10 == 0 else None
            if g:
                row.update(g)
            self.rows.append(row)

    def stop(self) -> None:
        self._stop.set()
        self.join()


def micro_benchmarks() -> dict:
    out: dict = {}
    try:
        vad = SileroVAD(default_settings.vad_model_path)
        x = synth_speech("micro benchmark for the voice activity detector")
        x = silence(2.0) if x is None else x
        n = len(x) // WINDOW
        t0 = time.perf_counter()
        for i in range(n):
            vad.prob(x[i * WINDOW:(i + 1) * WINDOW])
        out["silero_ms_per_32ms_window"] = round((time.perf_counter() - t0) * 1000 / n, 4)
    except Exception as exc:
        out["silero_error"] = str(exc)
    ff = FrameFilter()
    frames = [scene_image(i % 3, i, seed=i) for i in range(60)]
    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        ff.process(f, t=float(i))
    out["frame_filter_ms_per_frame_320x240"] = round((time.perf_counter() - t0) * 1000 / len(frames), 3)
    return out


async def load(sessions: int, turns: int, mode: str) -> tuple[list, dict]:
    s = bench_settings(mode)
    p = await build_providers(s)
    turn_rows: list[dict] = []

    async def worker(w: int) -> None:
        sess, sink = await make_session(s, p)
        for i in range(turns):
            for k in range(5):  # keep video flowing too
                sess.video.push(scene_image((i + k) % 3, k, seed=w * 100 + k))
            await feed(sess, utterance(i + w), realtime=True)
            end = await sink.wait("turn_end", i + 1, timeout=60)
            if sess.turns.assistant_active:
                await sess.interrupt("bench_cleanup")
            turn_rows.append({"worker": w, **{k: (end.get("metrics") or {}).get(k)
                                              for k in ("ttfab_ms", "asr_ms", "llm_ttft_ms",
                                                        "tts_first_byte_ms")}})
        await sess.close()

    await asyncio.gather(*(worker(w) for w in range(sessions)))
    return turn_rows, {"providers": provider_labels(p), "mode": "MOCK" if all(getattr(x, "info").mock for x in (p.asr, p.llm, p.tts) if x) else ("MIXED" if p.any_mock else "REAL")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--mode", choices=["mock", "configured"], default="mock")
    ap.add_argument("--out", default=default_settings.metrics_dir)
    a = ap.parse_args()
    micro = micro_benchmarks()
    sampler = Sampler()
    sampler.start()
    turn_rows, meta = asyncio.run(load(a.sessions, a.turns, a.mode))
    sampler.stop()
    cpu = [r["cpu_pct"] for r in sampler.rows]
    gpu = [r["gpu_util_pct"] for r in sampler.rows if "gpu_util_pct" in r]
    summary = {
        **meta, "concurrent_sessions": a.sessions, "turns_per_session": a.turns,
        "process_cpu_pct": summarize(cpu), "rss_mb": summarize(r["rss_mb"] for r in sampler.rows),
        "gpu_util_pct": summarize(gpu) if gpu else "GPU not available / not detected",
        "gpu_info": gpu_info(), "ttfab_ms_under_load": summarize(r["ttfab_ms"] for r in turn_rows),
        "micro": micro, "cpu_count": psutil.cpu_count(),
        "note": "CPU% is per-process and can exceed 100% on multi-core machines.",
    }
    csv_p, json_p = write_results(a.out, "profiling_results", sampler.rows, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "providers"}, indent=2))
    print(f"\nwrote {csv_p}\nwrote {json_p}")


if __name__ == "__main__":
    main()
