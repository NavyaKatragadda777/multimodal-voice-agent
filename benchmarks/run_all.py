"""Run the benchmark suite and write reports/results/SUMMARY.md.

    python -m benchmarks.run_all                 # providers from .env / auto-detect
    python -m benchmarks.run_all --mock          # additionally: all-mock reference runs
    python -m benchmarks.run_all --browser URL   # also the headless-Chrome e2e benchmark

Each result file name carries its provenance: *_real (all providers real),
*_mixed (some real, some mock or simulated), *_mock (all mock). They are never merged.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "results"


def run(args: list[str], env: dict | None = None) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True,
                   env={**os.environ, **(env or {})}, stdout=subprocess.DEVNULL)


def fmt(v: dict | None) -> str:
    if not v or not v.get("n"):
        return "n/a"
    return f"{v['mean']:.0f} / {v['median']:.0f} / {v['p95']:.0f} / {v['min']:.0f} / {v['max']:.0f}"


def summary_md() -> str:
    lines = [f"# Benchmark summary (generated {time.strftime('%Y-%m-%d %H:%M')})", "",
             "Values in ms: mean / median / p95 / min / max. *Class* = provenance of the providers that "
             "produced the measurements (REAL, MIXED or MOCK). MOCK and MIXED figures are not real-model performance.", "",
             *([] if list(OUT.glob("*_real.json")) else [
                 "> **No `latency_real` / `interruption_real` files exist**: no run had every provider real. "
                 "In the build environment no LLM or VLM endpoint was reachable, so the LLM was a labelled token "
                 "simulator. Run `python -m benchmarks.run_all` with real providers in `.env` to produce them.", ""]),
             "## TTFAB", "", "| File | Generated | Class | n ok | Headline metric | Value | < 500 ms | Providers |",
             "|---|---|---|---|---|---|---|---|"]
    for f in sorted(OUT.glob("latency_*.json")):
        s = json.loads(f.read_text())["summary"]
        f_gen = s.get("generated", "")
        key = "client_e2e_ms" if "client_e2e_ms" in s else "ttfab_from_last_voice_ms"
        prov = ", ".join(f"{k}={v}" for k, v in (s.get("providers_configured") or {}).items() if k != "device")
        lines.append(f"| {f.stem} | {f_gen[:16]} | {','.join(s['classes'])} | {s['successful']}/{s['iterations']} | {key} | "
                     f"{fmt(s.get(key))} | {s.get('pct_below_500ms_from_last_voice')}% | {prov} |")
    lines += ["", "## Interruption", "", "| File | Class | detection | generation cancel | server total | stale chunks |",
              "|---|---|---|---|---|---|"]
    for f in sorted(OUT.glob("interruption_*.json")):
        s = json.loads(f.read_text())["summary"]
        lines.append(f"| {f.stem} | {','.join(s['classes'])} | {fmt(s.get('detection_ms'))} | "
                     f"{fmt(s.get('generation_cancel_ms'))} | {fmt(s.get('server_total_ms'))} | {s.get('stale_chunks_total')} |")
    for f in sorted(OUT.glob("browser_e2e_*.json")):
        s = json.loads(f.read_text())["summary"]
        lines += ["", f"## Browser end-to-end ({f.stem}, {','.join(s['classes'])})", "",
                  f"- client_e2e_ms (last voiced capture → playback start): {fmt(s.get('client_e2e_ms'))}",
                  f"- client_e2e_interrupt_ms (onset capture → playback stopped): {fmt(s.get('client_e2e_interrupt_ms'))}",
                  f"- client_stop_ms: {fmt(s.get('client_stop_ms'))}; stale chunks: {s.get('stale_chunks_total')}"]
    ff = OUT / "frame_filter_results.json"
    if ff.exists():
        s = json.loads(ff.read_text())["summary"]
        lines += ["", "## Frame filtering", "", "| Sequence | Captured | Processed | Kept | Discarded % | Timely retention % |",
                  "|---|---|---|---|---|---|"]
        for k, v in s["per_sequence"].items():
            lines.append(f"| {k} | {v['captured']} | {v['processed']} | {v['kept']} | {v['discard_pct']} | {v['timely_retention_pct']} |")
        lines.append(f"\nPre-upgrade (global-only) ablation: {json.dumps(s.get('ablation_global_only'))}")
    ep = OUT / "endpoint_eval.json"
    if ep.exists():
        s = json.loads(ep.read_text())["summary"]
        lines += ["", "## Endpointing study (false termination and latency reported separately)", "",
                  "| Policy | False termination % (all conditions) | Endpoint latency ms mean / p95 |", "|---|---|---|"]
        for pname, v in s.get("overall", {}).items():
            lines.append(f"| {pname} | {v['false_termination_pct']} | {v['endpoint_latency_ms'].get('mean')} / "
                         f"{v['endpoint_latency_ms'].get('p95')} |")
        lines += ["", "| Policy | Condition | missed % | false termination % | latency mean / p95 | spurious starts |",
                  "|---|---|---|---|---|---|"]
        for c in s.get("per_condition", []):
            if c["policy"] in ("fixed_400", "adaptive+cue", "adaptive+cue_no_gate"):
                lat = c["endpoint_latency_ms"]
                lines.append(f"| {c['policy']} | {c['condition']} | {c['missed_pct']} | {c['false_termination_pct']} | "
                             f"{lat.get('mean')} / {lat.get('p95')} | {c['spurious_starts']} |")
    inc = OUT / "incremental_asr_eval.json"
    if inc.exists():
        s = json.loads(inc.read_text())["summary"]
        lines += ["", "## Incremental (segment-cached) ASR, real Moonshine", ""]
        for kind in ("synthetic", "human"):
            k = s[kind]
            lines.append(f"- {kind} (n={k['n']}): WER full {k['wer_full_mean']} vs incremental {k['wer_incremental_mean']}; "
                         f"critical-path decode ms {fmt(k['full_ms'])} vs {fmt(k['incremental_ms'])}")
    for tag in ("before", "after"):
        cp = OUT / f"critical_path_{tag}.json"
        if cp.exists():
            s = json.loads(cp.read_text())["summary"]
            lines.append(f"\n**Critical path {tag}** (median ms after last voiced audio): {json.dumps(s['stages_median_ms'])}; "
                         f"event-loop lag p95 {s['event_loop_lag_ms'].get('p95')} ms")
    pr = OUT / "profiling_results.json"
    if pr.exists():
        s = json.loads(pr.read_text())["summary"]
        lines += ["", "## Resources", "", f"- {s.get('concurrent_sessions')} sessions, class {s.get('mode')}: "
                  f"CPU % {fmt(s.get('process_cpu_pct'))}, RSS MB {fmt(s.get('rss_mb'))}, GPU: {s.get('gpu_util_pct')}",
                  f"- micro: {json.dumps(s.get('micro'))}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--mock", action="store_true", help="also run all-mock reference benchmarks")
    ap.add_argument("--browser", default="", help="URL of a running server for the Chrome benchmark")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    n = str(a.iterations)
    if not a.summary_only:
        run(["benchmarks.frame_filter_benchmark"])
        run(["benchmarks.endpoint_eval"])
        run(["benchmarks.latency_test", "--iterations", n, "--tag", "speculative"])
        run(["benchmarks.latency_test", "--iterations", n, "--no-speculation", "--tag", "no_speculation"])
        run(["benchmarks.latency_test", "--iterations", n, "--no-speculation", "--endpoint", "fixed",
             "--tag", "baseline_fixed400"])
        run(["benchmarks.interruption_test", "--iterations", n])
        run(["benchmarks.profiling", "--mode", "configured", "--sessions", "4", "--turns", "3"])
        if a.mock:
            run(["benchmarks.latency_test", "--iterations", n, "--mode", "mock"])
            run(["benchmarks.interruption_test", "--iterations", n, "--mode", "mock"])
        if a.browser:
            run(["benchmarks.browser_benchmark", "--url", a.browser, "--turns", n])
    md = summary_md()
    (OUT / "SUMMARY.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
