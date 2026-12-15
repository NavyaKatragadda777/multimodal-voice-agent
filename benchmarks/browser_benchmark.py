"""Browser end-to-end benchmark (headless Chrome, fake mic + camera).

The fake microphone loops a WAV: 1 s silence, a spoken question, then silence.
Each loop produces one assistant turn. Because the reply is longer than the
loop, the next repetition barges in on it. All metrics come from the real
frontend, using capture timestamps on the browser clock:

* client_e2e_ms             last voiced sample captured -> first reply audio scheduled to play
* client_e2e_interrupt_ms   speech onset captured -> all playback stopped
* client_stop_ms            interrupt message received -> playback stopped
plus the server-side records for the same turns.

    python app.py &      # with the providers to test
    python -m benchmarks.browser_benchmark --url http://127.0.0.1:8000 --turns 20
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import wave
from pathlib import Path

import httpx
import numpy as np

from benchmarks.fixtures import resample, silence, synth_speech
from benchmarks.latency_test import classify
from benchmarks.stats import summarize, write_results
from config import settings


def make_wav(path: Path, gap_s: float) -> float:
    x = np.concatenate([silence(1.0), synth_speech("Hello assistant, can you tell me what you see?"),
                        silence(gap_s)])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
        w.writeframes((np.clip(resample(x, 16000, 48000), -1, 1) * 32767).astype("<i2").tobytes())
    return len(x) / 16000


def main() -> None:
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--gap", type=float, default=2.2, help="silence after the question (s)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=settings.metrics_dir)
    a = ap.parse_args()
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    tmp = Path(tempfile.mkdtemp())
    loop_s = make_wav(tmp / "q.wav", a.gap)
    t_start = time.time()
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=chrome, args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={tmp / 'q.wav'}", "--autoplay-policy=no-user-gesture-required"])
        page = b.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(a.url)
        page.click("#startBtn")
        deadline = time.time() + loop_s * (a.turns + 4) + 30
        while time.time() < deadline:
            rec = httpx.get(a.url + "/api/metrics", timeout=5).json()["records"]
            ci = [r for r in rec.get("client_interrupt", []) if r["ts"] >= t_start]
            ct = [r for r in rec.get("client_turn", []) if r["ts"] >= t_start]
            if len(ci) >= a.turns and len(ct) >= a.turns:
                break
            time.sleep(2)
        page.screenshot(path=str(Path(a.out) / "browser_benchmark_ui.png"), full_page=True)
        b.close()
    rec = httpx.get(a.url + "/api/metrics", timeout=5).json()["records"]
    turns = {r["turn_id"]: r for r in rec.get("turn", []) if r["ts"] >= t_start}
    ints = {r["turn_id"]: r for r in rec.get("interrupt", []) if r["ts"] >= t_start}
    rows = []
    for r in [r for r in rec.get("client_turn", []) if r["ts"] >= t_start]:
        s = turns.get(r["turn_id"], {})
        rows.append({"kind": "turn", "turn_id": r["turn_id"], "client_e2e_ms": r.get("client_e2e_ms"),
                     "ttfab_from_last_voice_ms": s.get("ttfab_from_last_voice_ms"),
                     "ttfab_ms": s.get("ttfab_ms"), "endpoint_ms": s.get("endpoint_ms"),
                     "speculative": s.get("speculative"), "asr_ms": s.get("asr_ms"),
                     "llm_ttft_ms": s.get("llm_ttft_ms"), "tts_first_byte_ms": s.get("tts_first_byte_ms"),
                     "providers": r.get("providers"), "class": classify(r.get("providers") or {})})
    for r in [r for r in rec.get("client_interrupt", []) if r["ts"] >= t_start]:
        s = ints.get(r["turn_id"], {})
        rows.append({"kind": "interrupt", "turn_id": r["turn_id"],
                     "client_e2e_interrupt_ms": r.get("client_e2e_interrupt_ms"),
                     "client_stop_ms": r.get("client_stop_ms"), "rtt_ms": r.get("rtt_ms"),
                     "detection_ms": s.get("detection_ms"), "server_total_ms": s.get("server_total_ms"),
                     "stale_chunks": s.get("chunks_after_cancel"), "providers": s.get("providers")})
    tr = [r for r in rows if r["kind"] == "turn"]
    it = [r for r in rows if r["kind"] == "interrupt"]
    classes = sorted({r["class"] for r in tr})
    summary = {
        "measurement": ("headless Chrome with fake mic/camera against a live server; browser clock "
                        "with capture timestamps. Excludes physical mic/speaker latency."),
        "url": a.url, "classes": classes, "turns": len(tr), "interrupts": len(it),
        "client_e2e_ms": summarize(r["client_e2e_ms"] for r in tr),
        "server_ttfab_from_last_voice_ms": summarize(r["ttfab_from_last_voice_ms"] for r in tr),
        "server_ttfab_after_endpoint_ms": summarize(r["ttfab_ms"] for r in tr),
        "client_e2e_interrupt_ms": summarize(r["client_e2e_interrupt_ms"] for r in it),
        "client_stop_ms": summarize(r["client_stop_ms"] for r in it),
        "server_interrupt_total_ms": summarize(r["server_total_ms"] for r in it),
        "stale_chunks_total": sum((r["stale_chunks"] or 0) for r in it),
        "page_errors": errors,
    }
    if classes != ["REAL"]:
        summary["WARNING"] = f"Not an all-real run (classes={classes})."
    label = "real" if classes == ["REAL"] else ("mock" if classes == ["MOCK"] else "mixed")
    csv_p, json_p = write_results(a.out, "_".join(x for x in ("browser_e2e", label, a.tag) if x), rows, summary)
    print(json.dumps(summary, indent=2))
    print(f"wrote {csv_p}\nwrote {json_p}")


if __name__ == "__main__":
    main()
