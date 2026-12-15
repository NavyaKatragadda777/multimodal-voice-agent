"""Endpointing study: false termination vs. endpoint latency, per condition.

Conditions (espeak-ng speech, deterministic; each runs as one continuous stream
through a single VAD, as in a conversation):
* speed_slow / speed_normal / speed_fast  complete sentences at 120 / 165 / 220 wpm
* short       one- or two-word replies ("Yes.", "Stop.", "No thanks.")
* long        three sentences in one turn (~8-10 s) with sentence pauses
* hesitation  incomplete phrase + 200/300/450/700 ms pause + rest
* continuation questions that pause after a continuation word ("Can you tell me what ... ")
* restart     interrupted sentence restarted after a pause ("I want to... actually, what time is it?")
* noise_pink  normal sentences + continuous pink noise at 10 dB SNR
* noise_speech normal sentences + continuous background speech (TV) 20 dB below the user

Metrics, reported separately:
* false_termination_pct  an endpoint decided while the user still had speech to come
* missed_pct             utterance never detected
* spurious_starts        speech starts not caused by the user (background)
* endpoint_latency_ms    true end of speech -> endpoint decision (correctly ended utterances)

Real Silero VAD (+ real Moonshine ASR for transcript cues); offline replay, so
decisions depend only on the audio.

    python -m benchmarks.endpoint_eval
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import wave
import io
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.fixtures import resample, silence, synth_speech  # noqa: E402
from benchmarks.stats import summarize, write_results  # noqa: E402
from config import settings  # noqa: E402
from ingestion.endpointing import EndpointPolicy  # noqa: E402
from ingestion.vad import SAMPLE_RATE, SileroVAD, VADProcessor  # noqa: E402

SENTENCES = ["What time is it in Tokyo right now?", "Please turn off the lights.",
             "Can you see the mug on my desk?", "Thanks, that was really helpful.",
             "How many people are in this picture?", "Tell me a joke about cats."]
SHORT = ["Yes.", "Stop.", "No thanks.", "Okay.", "Sure.", "Wait."]
LONG = ["I went to the market this morning. They had fresh mangoes and strawberries. I bought enough for the whole week.",
        "My laptop has been really slow lately. It takes ages to start up. Do you think I need more memory?",
        "We are planning a trip to the mountains. The weather forecast looks good. What should I pack for three days?"]
HESITATION = [("I would like to order", "a large pizza with mushrooms."),
              ("The thing I am holding is", "a blue water bottle."),
              ("I think we should", "leave around six o'clock."),
              ("My favourite city is", "probably Lisbon.")]
CONTINUATION = [("Can you tell me what", "time it is in London?"),
                ("I was wondering if", "you could help me with this."),
                ("Could you describe the", "object on the table?"),
                ("Do you know where", "I left my keys?")]
RESTART = [("I want to", "actually, what time is it?"), ("Can you", "sorry, what is the weather like?"),
           ("So the", "never mind, how are you?")]
GAPS_MS = [200, 300, 450, 700]


def speak(text: str, wpm: int = 165) -> np.ndarray:
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    raw = subprocess.run([exe, "--stdout", "-v", "en-us", "-s", str(wpm), text],
                         capture_output=True, check=True).stdout
    with wave.open(io.BytesIO(raw)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        x = resample(x, w.getframerate(), SAMPLE_RATE)
    idx = np.flatnonzero(np.abs(x) > 0.01)
    return x[idx[0]: idx[-1] + 1]


def two_part(a: str, b: str, gap_ms: int) -> tuple[np.ndarray, int]:
    pa, pb = speak(a), speak(b)
    return np.concatenate([pa, silence(gap_ms / 1000, seed=gap_ms), pb]), len(pa) + int(gap_ms * 16)


def corpus() -> dict[str, list[dict]]:
    c: dict[str, list[dict]] = {}
    for name, wpm in (("speed_slow", 120), ("speed_normal", 165), ("speed_fast", 220)):
        c[name] = [{"audio": speak(t, wpm), "text": t} for t in SENTENCES]
    c["short"] = [{"audio": speak(t), "text": t} for t in SHORT]
    c["long"] = [{"audio": speak(t), "text": t} for t in LONG]
    c["hesitation"] = [{"audio": two_part(a, b, g)[0], "text": f"{a} ... {b}", "gap_ms": g}
                       for a, b in HESITATION for g in GAPS_MS]
    c["continuation"] = [{"audio": two_part(a, b, g)[0], "text": f"{a} ... {b}", "gap_ms": g}
                         for a, b in CONTINUATION for g in (300, 450, 700)]
    c["restart"] = [{"audio": two_part(a, b, g)[0], "text": f"{a} ... {b}", "gap_ms": g}
                    for a, b in RESTART for g in (350, 600)]
    c["noise_pink"] = [{"audio": speak(t), "text": t} for t in SENTENCES]
    c["noise_speech"] = [{"audio": speak(t), "text": t} for t in SENTENCES]
    return c


def _pink(n: int, rng) -> np.ndarray:
    f = np.fft.rfft(rng.standard_normal(n))
    f /= np.maximum(1.0, np.sqrt(np.arange(len(f))))
    x = np.fft.irfft(f, n)
    return (x / np.std(x)).astype(np.float32)


def build_stream(items: list[dict], condition: str, lead_s: float = 2.0, gap_s: float = 2.2):
    """Concatenate items into one session stream; returns audio and per-item (start, true_end)."""
    parts, spans, pos = [silence(lead_s, seed=7)], [], int(lead_s * SAMPLE_RATE)
    for i, it in enumerate(items):
        a = it["audio"]
        parts.append(a)
        spans.append((pos, pos + len(a)))
        pos += len(a)
        parts.append(silence(gap_s, seed=i))
        pos += int(gap_s * SAMPLE_RATE)
    x = np.concatenate(parts).astype(np.float32)
    speech_rms = float(np.sqrt(np.mean(np.concatenate([it["audio"] for it in items]) ** 2)))
    rng = np.random.default_rng(1)
    if condition == "noise_pink":
        x = x + _pink(len(x), rng) * speech_rms / 10 ** (10 / 20)
    elif condition == "noise_speech":
        bg = np.concatenate([speak(t, 180) for t in [
            "The news tonight covers the election results and the weather forecast for the weekend.",
            "Sports updates follow after the break with highlights from the match.",
            "In other news the city council approved the new budget for public transport."]])
        bg_rms = float(np.sqrt(np.mean(bg ** 2)))
        x = x + np.resize(bg, len(x)) * speech_rms / bg_rms * 10 ** (-20 / 20)
    return x.astype(np.float32), spans


def run_condition(items, condition, name, policy: EndpointPolicy, pause_ms: int, asr, gate: bool) -> tuple[list, dict]:
    audio, spans = build_stream(items, condition)
    vad = VADProcessor(SileroVAD(settings.vad_model_path), min_silence_ms=int(policy.base_ms),
                       pause_ms=pause_ms, resume_window_ms=1200 if policy.mode == "adaptive" else 0,
                       near_field_gate=gate)
    starts, ends = [], []
    reason = "initial"
    for k in range(0, len(audio), 512):
        for ev in vad.process(audio[k:k + 512], arrival_t=0.0):
            t = int(round(ev.stream_time_s * SAMPLE_RATE))
            if ev.type == "speech_start":
                d = policy.initial(vad.pauses_ms)
                vad.min_silence_ms, reason = int(d.endpoint_ms), d.reason
                starts.append(t)
            elif ev.type == "pause" and asr is not None:
                d = policy.with_transcript(asr(ev.audio), vad.pauses_ms)
                vad.min_silence_ms, reason = int(d.endpoint_ms), d.reason
            elif ev.type == "resume":
                d = policy.initial(vad.pauses_ms)
                vad.min_silence_ms, reason = int(d.endpoint_ms), d.reason
            elif ev.type == "speech_end":
                ends.append((t, reason, ev.endpoint_ms))
    rows, used_starts = [], set()
    tol = int(0.05 * SAMPLE_RATE)
    for (s0, s1), it in zip(spans, items):
        mine_s = [i for i, t in enumerate(starts) if s0 - tol * 4 <= t <= s1]
        used_starts.update(mine_s)
        mine_e = [e for e in ends if s0 < e[0] <= s1 + int(2.0 * SAMPLE_RATE)]
        detected = bool(mine_s)
        false_term = any(e[0] < s1 - tol for e in mine_e)
        final = [e for e in mine_e if e[0] >= s1 - tol]
        latency = (final[0][0] - s1) / SAMPLE_RATE * 1000 if final and not false_term else None
        rows.append({"policy": name, "condition": condition, "text": it["text"], "gap_ms": it.get("gap_ms", 0),
                     "seconds": round((s1 - s0) / SAMPLE_RATE, 2), "detected": detected,
                     "false_termination": false_term, "segments": len(mine_e),
                     "endpoint_latency_ms": None if latency is None else round(latency, 1),
                     "endpoint_ms_used": final[0][2] if final else None,
                     "reason": final[0][1] if final else None})
    spurious = len(starts) - len(used_starts)
    det = [r for r in rows if r["detected"]]
    summ = {"policy": name, "condition": condition, "n": len(rows),
            "missed_pct": round(100 * (1 - len(det) / len(rows)), 1),
            "false_termination_pct": round(100 * float(np.mean([r["false_termination"] for r in det])), 1) if det else None,
            "endpoint_latency_ms": summarize(r["endpoint_latency_ms"] for r in det if r["endpoint_latency_ms"] is not None),
            "spurious_starts": spurious}
    return rows, summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=settings.metrics_dir)
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--adaptive-bases", default="400",
                    help="comma-separated starting endpoints (ms) for the adaptive policy, e.g. 400,320,280")
    ap.add_argument("--only-adaptive", action="store_true", help="skip the fixed and no-gate baselines")
    a = ap.parse_args()
    c = corpus()
    asr = None
    if not a.no_asr:
        try:
            from speech.asr import SherpaOfflineASR
            asr = SherpaOfflineASR(settings.model_path(settings.sherpa_moonshine_dir), "moonshine", 2)._run
        except Exception as exc:
            print("transcript cues disabled:", exc)
    s = settings
    adaptive = lambda base=400: EndpointPolicy("adaptive", base, s.endpoint_min_ms, s.endpoint_max_ms)  # noqa: E731
    bases = [int(b) for b in a.adaptive_bases.split(",") if b.strip()]
    policies = [] if a.only_adaptive else [("fixed_300", EndpointPolicy("fixed", 300), 0, None, True),
                                           ("fixed_400", EndpointPolicy("fixed", 400), 0, None, True),
                                           ("fixed_600", EndpointPolicy("fixed", 600), 0, None, True)]
    for b in bases:
        policies.append(("adaptive+cue" if b == 400 else f"adaptive{b}+cue", adaptive(b),
                         min(s.speculative_pause_ms, b - 40), asr, True))
    if not a.only_adaptive:
        policies.append(("adaptive+cue_no_gate", adaptive(), s.speculative_pause_ms, asr, False))
    all_rows, summaries = [], []
    for pname, pol, pause, cue, gate in policies:
        for cond, items in c.items():
            if pname.endswith("no_gate") and not cond.startswith(("noise", "speed_normal", "short", "long")):
                continue  # the gate ablation only matters for noise / regression checks
            rows, summ = run_condition(items, cond, pname, pol, pause, cue, gate)
            all_rows += rows
            summaries.append(summ)
            lat = summ["endpoint_latency_ms"]
            print(f"{pname:22s} {cond:13s} n={summ['n']:2d} missed {summ['missed_pct']:5.1f}%  "
                  f"false-term {summ['false_termination_pct']}%  latency mean {lat.get('mean')} p95 {lat.get('p95')}  "
                  f"spurious {summ['spurious_starts']}")
    overall = {}
    for pname, *_ in policies:
        rs = [r for r in all_rows if r["policy"] == pname and r["detected"]]
        lat = [r["endpoint_latency_ms"] for r in rs if r["endpoint_latency_ms"] is not None]
        overall[pname] = {"false_termination_pct": round(100 * float(np.mean([r["false_termination"] for r in rs])), 1),
                          "endpoint_latency_ms": summarize(lat)}
    write_results(a.out, "endpoint_eval", all_rows, {
        "measurement": "offline replay of real Silero VAD (+ Moonshine cues) on espeak-ng speech; "
                       "audio-timeline latencies", "conditions": list(c), "per_condition": summaries,
        "overall": overall})
    for k, v in overall.items():
        print(f"OVERALL {k:22s} false-term {v['false_termination_pct']}%  latency {v['endpoint_latency_ms'].get('mean')} / p95 {v['endpoint_latency_ms'].get('p95')}")


if __name__ == "__main__":
    main()
