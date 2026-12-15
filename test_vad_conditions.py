"""Endpointing under realistic conditions (real Silero VAD, espeak-ng speech):
premature and delayed endpoints, resumption, background noise, short/long utterances."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.endpoint_eval import build_stream, run_condition, speak, two_part
from benchmarks.fixtures import silence
from config import Settings
from ingestion.endpointing import EndpointPolicy
from ingestion.vad import SileroVAD, VADProcessor
from tests.conftest import needs_espeak

pytestmark = needs_espeak
S = Settings()


def adaptive():
    return EndpointPolicy("adaptive", 400, S.endpoint_min_ms, S.endpoint_max_ms)


def summary(items, cond, policy, pause=160, cue=None, gate=True):
    return run_condition(items, cond, "t", policy, pause, cue, gate)[1]


def test_short_utterances_detected_and_ended_promptly():
    items = [{"audio": speak(t), "text": t} for t in ["Yes.", "Stop.", "No thanks."]]
    s = summary(items, "short", adaptive())
    assert s["missed_pct"] == 0 and s["false_termination_pct"] == 0
    assert s["endpoint_latency_ms"]["max"] < 400 + 120  # no delayed endpoint


def test_long_utterance_not_cut_with_conservative_endpoint():
    t = "My laptop has been really slow lately. It takes ages to start up. Do you think I need more memory?"
    s = summary([{"audio": speak(t), "text": t}], "long", EndpointPolicy("fixed", 600), pause=0)
    assert s["false_termination_pct"] == 0 and s["missed_pct"] == 0


def test_premature_endpoint_baseline_vs_continuation_cue():
    audio, _ = two_part("I would like to order", "a large pizza with mushrooms.", 450)
    items = [{"audio": audio, "text": "x"}]
    assert summary(items, "hesitation", EndpointPolicy("fixed", 300), pause=0)["false_termination_pct"] == 100
    cue = lambda a: "I would like to order a"  # noqa: E731  (transcript at the pause ends in "a")
    assert summary(items, "hesitation", adaptive(), cue=cue)["false_termination_pct"] == 0


def test_punctuated_fragment_still_counts_as_continuation():
    audio, _ = two_part("Can you tell me what", "time it is in London?", 450)
    cue = lambda a: "Can you tell me what?"  # noqa: E731  (ASR punctuates the fragment)
    assert summary([{"audio": audio, "text": "x"}], "continuation", adaptive(), cue=cue)["false_termination_pct"] == 0


def test_delayed_endpoint_bounded_for_complete_sentences():
    items = [{"audio": speak(t), "text": t} for t in
             ["What time is it in Tokyo right now?", "Please turn off the lights.", "Tell me a joke about cats."]]
    s = summary(items, "speed_normal", adaptive(), cue=lambda a: "Please turn off the lights.")
    assert s["false_termination_pct"] == 0
    assert s["endpoint_latency_ms"]["mean"] < 480, s  # ~400 ms threshold + window granularity


def test_speech_resumption_emits_pause_and_resume():
    a, b = speak("I think we should"), speak("leave around six.")
    x = np.concatenate([silence(0.5), a, silence(0.3), b, silence(1.0)])
    v = VADProcessor(SileroVAD(S.vad_model_path), min_silence_ms=600, pause_ms=160)
    evs = [e.type for k in range(0, len(x), 512) for e in v.process(x[k:k + 512], arrival_t=0.0)]
    assert evs[0] == "speech_start" and "pause" in evs and "resume" in evs
    assert evs.count("speech_end") == 1 and evs[-1] == "speech_end"
    assert v.pauses_ms and 200 <= v.pauses_ms[-1] <= 400  # the resumed pause was learned


@pytest.mark.parametrize("snr_db", [10, 0])
def test_stationary_noise_no_spurious_starts(snr_db):
    items = [{"audio": speak(t), "text": t} for t in ["Please turn off the lights.", "How many people are here?"]]
    audio, spans = build_stream(items, "speed_normal")
    rng = np.random.default_rng(0)
    rms = float(np.sqrt(np.mean(np.concatenate([i["audio"] for i in items]) ** 2)))
    x = (audio + rng.standard_normal(len(audio)).astype(np.float32) * rms / 10 ** (snr_db / 20)).astype(np.float32)
    v = VADProcessor(SileroVAD(S.vad_model_path))
    evs = [e for k in range(0, len(x), 512) for e in v.process(x[k:k + 512], arrival_t=0.0)]
    assert [e.type for e in evs] == ["speech_start", "speech_end"] * 2


def test_background_speech_does_not_hold_the_turn_open():
    """TV 20 dB below the user, already playing: correct start and a prompt endpoint."""
    items = [{"audio": speak(t), "text": t} for t in ["What time is it in Tokyo right now?",
                                                       "Please turn off the lights.", "Can you see the mug?"]]
    gated = summary(items, "noise_speech", EndpointPolicy("fixed", 400), pause=0, gate=True)
    ungated = summary(items, "noise_speech", EndpointPolicy("fixed", 400), pause=0, gate=False)
    assert ungated["missed_pct"] > 50  # without the gate the turn never ends
    assert gated["missed_pct"] <= 34 and gated["false_termination_pct"] == 0


def test_gate_is_inactive_in_a_quiet_room():
    items = [{"audio": speak(t), "text": t} for t in ["Please turn off the lights.", "Tell me a joke about cats."]]
    audio, _ = build_stream(items, "speed_normal")
    runs = []
    for gate in (True, False):
        v = VADProcessor(SileroVAD(S.vad_model_path), near_field_gate=gate)
        runs.append([(e.type, round(e.stream_time_s, 3)) for k in range(0, len(audio), 512)
                     for e in v.process(audio[k:k + 512], arrival_t=0.0)])
    assert runs[0] == runs[1]  # identical decisions: no clean-room regression
