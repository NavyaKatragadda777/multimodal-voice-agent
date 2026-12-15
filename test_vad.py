"""VAD and audio-ingestion tests."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.fixtures import chunks, silence, synth_speech, to_pcm16
from config import Settings
from ingestion.audio_stream import AudioIngestor
from ingestion.vad import EnergyVAD, SileroVAD, VADProcessor, create_vad_backend
from tests.conftest import needs_espeak

MODEL = Settings().vad_model_path


def silero_or_skip():
    try:
        return SileroVAD(MODEL)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Silero model unavailable: {exc}")


def run(proc: VADProcessor, audio: np.ndarray, ms: int = 32):
    events = []
    for c in chunks(audio, ms):
        events += proc.process(c)
    return events


@pytest.mark.parametrize("backend", ["silero", "energy"])
def test_silence_produces_no_events(backend):
    vad = silero_or_skip() if backend == "silero" else EnergyVAD()
    events = run(VADProcessor(vad), silence(3.0, noise_db=-55))
    assert events == []


@needs_espeak
def test_silero_detects_real_speech_start_and_end():
    speech = synth_speech("Hello, can you tell me what is on the table in front of me?")
    audio = np.concatenate([silence(1.0), speech, silence(1.2)])
    events = run(VADProcessor(silero_or_skip(), min_silence_ms=400), audio)
    types = [e.type for e in events]
    assert types[0] == "speech_start" and "speech_end" in types
    start = events[0].stream_time_s
    assert 0.9 <= start <= 1.4, start  # speech begins at 1.0 s
    end = next(e for e in events if e.type == "speech_end")
    utt = len(end.audio) / 16000
    assert abs(utt - len(speech) / 16000) < 1.0  # includes pre-roll + hangover


@needs_espeak
def test_two_utterances_give_two_turns():
    s = synth_speech("First sentence here.")
    audio = np.concatenate([silence(0.5), s, silence(1.0), s, silence(1.0)])
    events = run(VADProcessor(silero_or_skip()), audio)
    assert [e.type for e in events] == ["speech_start", "speech_end"] * 2


@needs_espeak
def test_chunk_size_independence():
    s = synth_speech("Chunk size should not matter.")
    audio = np.concatenate([silence(0.5), s, silence(1.0)])
    a = [(e.type, round(e.stream_time_s, 3)) for e in run(VADProcessor(SileroVAD(MODEL)), audio, 20)]
    b = [(e.type, round(e.stream_time_s, 3)) for e in run(VADProcessor(SileroVAD(MODEL)), audio, 100)]
    assert a == b and len(a) == 2


def test_energy_vad_detects_tone_bursts():
    sr = 16000
    t = np.arange(int(0.8 * sr)) / sr
    burst = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    audio = np.concatenate([silence(1.0, noise_db=-50), burst, silence(1.0, noise_db=-50)])
    events = run(VADProcessor(EnergyVAD(), min_silence_ms=300), audio)
    assert [e.type for e in events] == ["speech_start", "speech_end"]


def test_factory_falls_back_to_energy_when_model_missing():
    vad = create_vad_backend("auto", "/nonexistent/model.onnx")
    assert vad.name == "energy"


def test_max_utterance_forces_end():
    sr = 16000
    t = np.arange(int(3 * sr)) / sr
    tone = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    proc = VADProcessor(EnergyVAD(), max_utterance_s=1.0)
    events = run(proc, np.concatenate([silence(0.5, noise_db=-50), tone]))
    assert "speech_end" in [e.type for e in events]


# ---------------------------------------------------------------- ingestion
def test_audio_ingestor_decodes_pcm16():
    ing = AudioIngestor()
    x = np.array([0.0, 0.5, -0.5, 0.999], dtype=np.float32)
    out = ing.ingest(to_pcm16(x))
    assert np.allclose(out, x, atol=1e-3)
    assert ing.stats.chunks == 1 and ing.stats.samples == 4


def test_audio_ingestor_handles_malformed_and_empty():
    ing = AudioIngestor()
    assert ing.ingest(b"").size == 0
    out = ing.ingest(b"\x00\x01\x02")  # odd length: trailing byte dropped
    assert out.size == 1
    assert ing.stats.malformed == 2


def test_continuous_ingestion_ring_buffer_bounded_and_gaps():
    ing = AudioIngestor(ring_seconds=1.0)
    t = 0.0
    for i in range(200):  # 200 x 20 ms = 4 s of audio
        t += 0.02 if i != 100 else 0.5  # one network stall
        ing.ingest(to_pcm16(np.zeros(320, np.float32)), now=t)
    assert abs(ing.stats.seconds - 4.0) < 1e-6
    assert len(ing.recent(10)) == 16000  # ring capped at 1 s
    assert ing.stats.gaps == 1
