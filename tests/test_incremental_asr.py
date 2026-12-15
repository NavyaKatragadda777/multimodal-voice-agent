"""Segment-cached incremental transcription: correctness, accuracy cost, reuse."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np
import pytest

from speech.model_files import check as model_problem

from benchmarks.fixtures import silence, synth_speech
from config import Settings
from speech.asr import MockASR
from speech.incremental_asr import IncrementalTranscriber, join_segments
from tests.conftest import needs_espeak
from tests.test_providers import _wer

S = Settings()
MOONSHINE = Path(S.model_path(S.sherpa_moonshine_dir))
LONG = [("I would like to know", "what the weather will be like tomorrow", "and whether I need an umbrella."),
        ("Can you look at the object", "I am holding in my left hand", "and tell me what it is?"),
        ("So yesterday I went to the market", "and bought some apples and bananas", "for the whole family.")]


def test_join_segments_rules():
    assert join_segments(["I would like to order.", "A large pizza."]) == "I would like to order a large pizza."
    assert join_segments(["Is it raining?", "Tell me."]) == "Is it raining? tell me."
    assert join_segments(["So.", "I think so."]) == "So I think so."
    assert join_segments(["", "hello"]) == "hello"


async def test_tail_only_is_decoded_and_text_joined():
    asr = MockASR(delay_ms=0)
    asr.script.extend(["Tail part."])
    inc = IncrementalTranscriber(asr)
    inc.cache(16000, "Cached head.")
    r = await inc.transcribe(np.zeros(40000, np.float32))
    assert r.text == "Cached head tail part." and r.tail_s == pytest.approx(1.5) and r.reused_s == 1.0


async def test_background_transcription_runs_once_for_long_tail():
    asr = MockASR(delay_ms=5)
    asr.script.extend(["bg segment.", "tail."])
    inc = IncrementalTranscriber(asr, min_background_s=2.0)
    inc.maybe_background(np.zeros(16000, np.float32))  # 1 s pending: too short
    assert inc._bg is None
    utt = np.zeros(48000, np.float32)
    inc.maybe_background(utt)
    inc.maybe_background(utt)  # already running: no second task
    await inc._bg
    assert inc.cached_end == 48000 and inc.background_runs == 1
    r = await inc.transcribe(np.zeros(64000, np.float32))
    assert r.text == "bg segment tail." and r.reused_s == 3.0


def _utterance(parts, gap=0.45):
    segs, cuts, pos = [], [], 0
    for i, p in enumerate(parts):
        a = synth_speech(p)
        a = a[np.flatnonzero(np.abs(a) > 0.01)[0]: np.flatnonzero(np.abs(a) > 0.01)[-1] + 1]
        segs.append(a)
        pos += len(a)
        if i < len(parts) - 1:
            segs.append(silence(gap, seed=i))
            pos += int(gap * 16000)
            cuts.append(pos - int(gap * 16000 / 2))  # cut in the middle of the silence
    return np.concatenate(segs), cuts


@needs_espeak
@pytest.mark.skipif(bool(model_problem(str(MOONSHINE), "moonshine")),
                    reason=model_problem(str(MOONSHINE), "moonshine") or "")
async def test_incremental_accuracy_and_speed_vs_full_decode():
    from speech.asr import SherpaOfflineASR
    asr = SherpaOfflineASR(str(MOONSHINE), "moonshine")
    await asr.warmup()
    wer_full, wer_inc, t_full, t_inc = [], [], [], []
    for parts in LONG:
        audio, cuts = _utterance(parts)
        ref = " ".join(parts)
        t0 = time.perf_counter()
        full = await asr.transcribe(audio)
        t_full.append(time.perf_counter() - t0)
        inc = IncrementalTranscriber(asr)
        for c in cuts:  # segments cached while the user was still talking (off the critical path)
            inc.cache(c, (await asr.transcribe(audio[inc.cached_end:c])).text)
        t0 = time.perf_counter()
        r = await inc.transcribe(audio)  # critical path: tail only
        t_inc.append(time.perf_counter() - t0)
        wer_full.append(_wer(ref, full.text))
        wer_inc.append(_wer(ref, r.text))
    assert np.mean(wer_inc) <= np.mean(wer_full) + 0.08, (wer_full, wer_inc)
    assert np.mean(t_inc) < 0.75 * np.mean(t_full), (t_full, t_inc)


@needs_espeak
async def test_session_reuses_discarded_speculation_transcript():
    from inference.providers import build_providers
    from session import Session
    from tests.conftest import FakeSocket, mock_settings
    from tests.test_endpointing import feed_ts
    s = mock_settings(endpoint_mode="fixed", vad_min_silence_ms=700, merge_window_s=0.0)
    p = await build_providers(s, warmup=False)
    p.mock_asr.script.extend(["first part.", "second part.", "x", "y"])
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    audio, _ = _utterance(["I would like to know", "what time it is"], gap=0.4)
    await feed_ts(sess, np.concatenate([silence(0.3), audio, silence(1.0)]))
    end = await sock.wait_for("turn_end", timeout=10)
    m = end["metrics"]
    assert sess.spec_stats["discarded"] >= 1
    assert m["asr_reused_s"] and m["asr_reused_s"] > 0.5 and m["asr_tail_s"] < m["utterance_s"]
    assert sock.of("transcript")[-1]["text"].startswith("first part second part")
    await sess.close()
