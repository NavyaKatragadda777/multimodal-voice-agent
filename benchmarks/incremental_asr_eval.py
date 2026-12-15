"""Accuracy/latency of segment-cached (incremental) ASR vs. whole-utterance decoding.

Real Moonshine-tiny ASR. Utterances: espeak-ng multi-phrase sentences with
pauses, and LibriSpeech human recordings cut at the pauses Silero finds (>= 200 ms).

    python -m benchmarks.incremental_asr_eval
"""
from __future__ import annotations

import asyncio
import json
import time
import wave

import numpy as np

from benchmarks.fixtures import resample, silence, synth_speech
from benchmarks.stats import summarize, write_results
from config import settings as s
from ingestion.vad import SileroVAD, WINDOW
from speech.asr import SherpaOfflineASR
from speech.incremental_asr import IncrementalTranscriber
from tests.test_providers import _wer

SYNTH = [("I would like to know", "what the weather will be like tomorrow", "and whether I need an umbrella."),
         ("Can you look at the object", "I am holding in my left hand", "and tell me what it is?"),
         ("So yesterday I went to the market", "and bought some apples and bananas", "for the whole family."),
         ("Please remind me", "to call my sister at six", "and to buy milk on the way home."),
         ("The meeting with the design team", "has been moved to Thursday afternoon", "because the room was booked."),
         ("What do you think", "about the colour of this wall", "compared to the one behind me?")]


def synth_case(parts, gap=0.4):
    segs, cuts, pos = [], [], 0
    for i, p in enumerate(parts):
        a = synth_speech(p)
        idx = np.flatnonzero(np.abs(a) > 0.01)
        a = a[idx[0]: idx[-1] + 1]
        segs.append(a); pos += len(a)
        if i < len(parts) - 1:
            n = int(gap * 16000)
            segs.append(silence(gap, seed=i)); cuts.append(pos + n // 2); pos += n
    return np.concatenate(segs + [silence(0.2)]), cuts


def human_cases(cut_windows: int = 3):
    d = s.model_path(s.sherpa_moonshine_dir) + "/test_wavs/"
    refs = dict(l.split(" ", 1) for l in open(d + "trans.txt").read().splitlines())
    vad = SileroVAD(s.vad_model_path)
    out = []
    for name, ref in refs.items():
        with wave.open(d + name) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
            x = resample(x, w.getframerate(), 16000)
        vad.reset()
        probs = [vad.prob(x[i:i + WINDOW]) for i in range(0, len(x) - WINDOW, WINDOW)]
        cuts, run = [], 0
        for i, p in enumerate(probs):
            run = run + 1 if p < 0.35 else 0
            if run == cut_windows:  # silence long enough for a background cut (3 windows = 96 ms)
                cuts.append((i - cut_windows // 2) * WINDOW)
        cuts = [c for c in cuts if 16000 < c < len(x) - 16000]
        cuts = [c for i, c in enumerate(cuts) if i == 0 or c - cuts[i - 1] > 2 * 16000]  # segments >= 2 s
        out.append((name, x, cuts, ref))
    return out


async def main() -> None:
    asr = SherpaOfflineASR(s.model_path(s.sherpa_moonshine_dir), "moonshine")
    await asr.warmup()
    cases = [(f"synth{i}", *synth_case(p), " ".join(p)) for i, p in enumerate(SYNTH)] + human_cases()
    rows = []
    for name, audio, cuts, ref in cases:
        tf, ti = [], []
        for _ in range(3):
            t = time.perf_counter(); full = await asr.transcribe(audio); tf.append(time.perf_counter() - t)
            inc = IncrementalTranscriber(asr)
            for c in cuts:
                inc.cache(c, (await asr.transcribe(audio[inc.cached_end:c])).text)
            t = time.perf_counter(); r = await inc.transcribe(audio); ti.append(time.perf_counter() - t)
        rows.append({"case": name, "kind": "human" if name.endswith(".wav") else "synthetic",
                     "seconds": round(len(audio) / 16000, 2), "cuts": len(cuts),
                     "full_ms": round(min(tf) * 1000, 1), "incremental_ms": round(min(ti) * 1000, 1),
                     "wer_full": round(_wer(ref, full.text), 3), "wer_incremental": round(_wer(ref, r.text), 3),
                     "full_text": full.text, "incremental_text": r.text})
        print(rows[-1]["case"], rows[-1]["seconds"], rows[-1]["cuts"], rows[-1]["full_ms"], rows[-1]["incremental_ms"],
              rows[-1]["wer_full"], rows[-1]["wer_incremental"])
    summ = {"measurement": "real Moonshine-tiny on CPU; critical-path decode time (cached segments excluded)"}
    for kind in ("synthetic", "human"):
        rs = [r for r in rows if r["kind"] == kind]
        summ[kind] = {"n": len(rs), "wer_full_mean": round(float(np.mean([r["wer_full"] for r in rs])), 3),
                      "wer_incremental_mean": round(float(np.mean([r["wer_incremental"] for r in rs])), 3),
                      "full_ms": summarize(r["full_ms"] for r in rs),
                      "incremental_ms": summarize(r["incremental_ms"] for r in rs)}
    write_results(s.metrics_dir, "incremental_asr_eval", rows, summ)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
