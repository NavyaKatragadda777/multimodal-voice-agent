"""Voice Activity Detection.

Two backends:
* ``SileroVAD``  - the real Silero VAD model run through ONNX Runtime (no torch
  needed). Expects 512-sample windows at 16 kHz.
* ``EnergyVAD``  - a lightweight adaptive-energy fallback used when the Silero
  model file or onnxruntime is unavailable.

``VADProcessor`` wraps either backend with a hysteresis state machine that
emits ``speech_start`` / ``speech_end`` events and keeps a pre-roll buffer so
the start of each utterance is not clipped.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

log = logging.getLogger(__name__)

WINDOW = 512  # samples @16 kHz = 32 ms
SAMPLE_RATE = 16000
WINDOW_MS = WINDOW * 1000 / SAMPLE_RATE


class VADBackend(Protocol):
    name: str

    def prob(self, window: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class SileroVAD:
    """Silero VAD v5/v6 via onnxruntime, streaming with recurrent state."""

    name = "silero"
    CONTEXT = 64

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        import onnxruntime as ort  # local import: optional dependency

        if not Path(model_path).exists():
            raise FileNotFoundError(model_path)
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self._sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT), dtype=np.float32)

    def prob(self, window: np.ndarray) -> float:
        x = window.astype(np.float32, copy=False).reshape(1, -1)
        if x.shape[1] != WINDOW:
            raise ValueError(f"Silero expects {WINDOW} samples, got {x.shape[1]}")
        inp = np.concatenate([self._context, x], axis=1)
        out, self._state = self._sess.run(
            None, {"input": inp, "state": self._state, "sr": self._sr}
        )
        self._context = inp[:, -self.CONTEXT :]
        return float(out[0][0])


class EnergyVAD:
    """Adaptive RMS-energy VAD. Crude but dependency-free fallback."""

    name = "energy"

    def __init__(self, ratio: float = 3.0, floor_db: float = -50.0) -> None:
        self.ratio = ratio
        self.floor = 10 ** (floor_db / 20)
        self.reset()

    def reset(self) -> None:
        self._noise = self.floor

    def prob(self, window: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64))) + 1e-12)
        score = rms / max(self._noise, self.floor)
        p = float(np.clip((score - 1.0) / (self.ratio - 1.0), 0.0, 1.0))
        if p < 0.3:  # adapt noise floor only on non-speech
            self._noise = 0.95 * self._noise + 0.05 * rms
        return p


def create_vad_backend(backend: str, model_path: str, device: str = "cpu") -> VADBackend:
    if backend in ("auto", "silero"):
        try:
            vad = SileroVAD(model_path, device)
            log.info("VAD backend: Silero (onnxruntime) from %s", model_path)
            return vad
        except Exception as exc:  # pragma: no cover - depends on environment
            if backend == "silero":
                raise
            log.warning("Silero VAD unavailable (%s); using energy VAD fallback", exc)
    log.info("VAD backend: energy fallback")
    return EnergyVAD()


@dataclass
class VADEvent:
    """``speech_start`` | ``pause`` (short silence, speculative) | ``resume`` (voice
    returned after a pause) | ``speech_end`` (endpoint confirmed).

    Times: ``*_t`` are server ``perf_counter()`` seconds; ``*_client_ms`` are the
    browser's ``performance.now()`` milliseconds (present when the client sends
    timestamped audio). Window times are interpolated within each audio chunk.
    """

    type: str
    t: float  # perf_counter() when the event was detected
    stream_time_s: float  # position in the audio stream
    audio: Optional[np.ndarray] = None  # utterance audio (pause / speech_end)
    voiced_onset_t: Optional[float] = None  # start of first voiced window
    last_voiced_t: Optional[float] = None  # end of last voiced window
    voiced_onset_client_ms: Optional[float] = None
    last_voiced_client_ms: Optional[float] = None
    silence_ms: float = 0.0  # silence length at the time of the event
    endpoint_ms: float = 0.0  # endpoint threshold that applied


@dataclass
class VADProcessor:
    backend: VADBackend
    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_speech_ms: int = 96
    min_silence_ms: int = 400  # endpoint (may be changed at any time by the session)
    preroll_ms: int = 300
    max_utterance_s: float = 30.0
    pause_ms: int = 0  # >0 enables "pause"/"resume" events for speculative turns
    near_field_gate: bool = True  # relative-energy gate against background speech (TV, others)
    gate_db: float = 18.0  # in speech: windows this far below the user's level count as silence
    onset_margin_db: float = 6.0  # onset must exceed the ambient level by this much
    resume_window_ms: int = 0  # >0: any restart this soon after an endpoint counts as a hesitation
    # (offline evaluation only; the live session learns only from continuation merges)

    in_speech: bool = field(default=False, init=False)
    last_prob: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, int(self.preroll_ms / WINDOW_MS)))
        self._utt: list[np.ndarray] = []
        self._voiced_run = 0
        self._silence_run = 0
        self._samples_seen = 0
        self._onset: tuple[Optional[float], Optional[float]] = (None, None)
        self._last_voiced: tuple[Optional[float], Optional[float]] = (None, None)
        self._paused = False
        self._ended_at_samples: Optional[int] = None
        self._ambient_db: deque[float] = deque(maxlen=100)  # ~3.2 s of non-utterance windows
        self._ambient_speech: deque[bool] = deque(maxlen=100)  # did Silero fire on them?
        self._utt_voiced_db: list[float] = []
        self.last_raw_prob = 0.0
        self.gated_windows = 0
        self.takeovers = 0
        self.quick_resumes = 0
        self.pauses_ms: deque[float] = deque(maxlen=64)  # intra-utterance pauses that resumed
        self.windows_processed = 0
        self.total_infer_s = 0.0

    def reset(self) -> None:
        self.backend.reset()
        self.in_speech = False
        self.__post_init__()

    @property
    def silence_windows(self) -> int:
        return self._silence_run if self.in_speech else 0

    @property
    def silence_ms(self) -> float:
        return self._silence_run * WINDOW_MS if self.in_speech else 0.0

    def process(self, samples: np.ndarray, arrival_t: Optional[float] = None,
                client_ms: Optional[float] = None) -> list[VADEvent]:
        """Feed float32 mono 16 kHz samples; return any events produced.

        ``arrival_t`` / ``client_ms`` are the server / client times of the *last*
        sample of this chunk; earlier windows are back-dated by their offset.
        """
        arrival_t = arrival_t if arrival_t is not None else time.perf_counter()
        self._pending = np.concatenate([self._pending, samples.astype(np.float32, copy=False)])
        L = len(self._pending)
        events: list[VADEvent] = []
        n_windows = L // WINDOW
        for i in range(n_windows):
            w = self._pending[i * WINDOW : (i + 1) * WINDOW]
            back_s = (L - (i + 1) * WINDOW) / SAMPLE_RATE  # window end -> chunk end
            t_end = arrival_t - back_s
            c_end = None if client_ms is None else client_ms - back_s * 1000
            t0 = time.perf_counter()
            p = self._gate(w, self.backend.prob(w))
            self.total_infer_s += time.perf_counter() - t0
            self.windows_processed += 1
            self.last_prob = p
            self._samples_seen += WINDOW
            ev = self._step(w, p, t_end, c_end)
            if ev:
                events.append(ev)
        self._pending = self._pending[n_windows * WINDOW :]
        return events

    @property
    def background_speechlike(self) -> bool:
        """Silero fired on >= 15 % of recent ambient windows: a TV / other talkers are present."""
        n = len(self._ambient_speech)
        if n < 3:
            return False
        frac = float(np.mean(self._ambient_speech))
        return frac >= 0.15 if n >= 10 else frac >= 0.5  # little history: need clear evidence

    def _gate(self, w: np.ndarray, p: float) -> float:
        """Near-field gate against *speech-like* background (TV, other talkers).

        Silero detects any speech, including a talker 20-30 dB below the user, which
        then starts turns and prevents endpoints (measured: 67 % of utterances never
        ended). Stationary noise is handled well by Silero alone (no false starts at
        0 dB SNR), so the gate engages only when the background has been speech-like;
        otherwise windows pass unchanged and clean-room behaviour is identical.
        """
        self.last_raw_prob = p
        if not self.near_field_gate:
            return p
        db = 10 * np.log10(float(np.mean(np.square(w, dtype=np.float64))) + 1e-12)
        if not self.in_speech:
            amb = float(np.percentile(self._ambient_db, 80)) if len(self._ambient_db) >= 3 else -90.0
            self._ambient_db.append(db)
            self._ambient_speech.append(p >= self.threshold)
            if p >= self.threshold and amb > -60.0 and db < amb + self.onset_margin_db \
                    and self.background_speechlike:
                self.gated_windows += 1
                return 0.0  # not louder than the (speech-like) background: not the user
            return p
        if p >= self.threshold:
            self._utt_voiced_db.append(db)
            self._foreground_takeover()
        if len(self._utt_voiced_db) >= 3 and self.background_speechlike:
            fg = float(np.percentile(self._utt_voiced_db[-200:], 90))
            amb = float(np.percentile(self._ambient_db, 80))
            # background talk must not hold the turn open; stay >= 6 dB under the user
            floor = max(fg - self.gate_db, min(amb + 3.0, fg - 6.0))
            if db < floor:
                self.gated_windows += 1
                self._ambient_db.append(db)
                self._ambient_speech.append(p >= self.threshold)
                return 0.0
        return p

    def _foreground_takeover(self) -> None:
        """Startup ambiguity: if a TV is already talking when the session starts, its first
        words look like a user onset. When a much louder talker (the user, near the mic)
        then takes over, the "utterance" shows a sustained level jump. The earlier part is
        reclassified as background so the gate engages and the turn can end."""
        v = self._utt_voiced_db
        if len(v) < 45 or self.background_speechlike:
            return
        early, recent = float(np.median(v[:-6])), float(np.median(v[-6:]))
        if recent > early + 12.0:
            for d in v[:-6]:
                self._ambient_db.append(d)
                self._ambient_speech.append(True)
            self._utt_voiced_db = v[-6:]
            self.takeovers += 1

    def _event(self, typ: str, audio: Optional[np.ndarray] = None) -> VADEvent:
        return VADEvent(typ, time.perf_counter(), self._samples_seen / SAMPLE_RATE, audio,
                        self._onset[0], self._last_voiced[0], self._onset[1], self._last_voiced[1],
                        self.silence_ms, float(self.min_silence_ms))

    def _step(self, w: np.ndarray, p: float, t_end: float, c_end: Optional[float]) -> Optional[VADEvent]:
        min_speech_w = max(1, round(self.min_speech_ms / WINDOW_MS))
        win_s = WINDOW_MS / 1000
        if not self.in_speech:
            self._preroll.append(w)
            if p >= self.threshold:
                if self._voiced_run == 0:  # onset = start of this window (conservative)
                    self._onset = (t_end - win_s, None if c_end is None else c_end - WINDOW_MS)
                self._voiced_run += 1
                if self._voiced_run >= min_speech_w:
                    if self._ended_at_samples is not None and self.resume_window_ms:
                        gap_ms = (self._samples_seen - self._ended_at_samples) * 1000 / SAMPLE_RATE \
                            - self._voiced_run * WINDOW_MS + self.min_silence_ms
                        if gap_ms - self.min_silence_ms < self.resume_window_ms:
                            self.pauses_ms.append(gap_ms)  # the endpoint cut a hesitation
                            self.quick_resumes += 1
                    self.in_speech = True
                    self._silence_run = 0
                    self._paused = False
                    self._utt_voiced_db = []
                    for _ in range(min(self._voiced_run, len(self._ambient_db))):
                        self._ambient_db.pop()  # those windows were the user's onset, not ambient
                        self._ambient_speech.pop()
                    self._utt = list(self._preroll)
                    self._last_voiced = (t_end, c_end)
                    return self._event("speech_start")
            else:
                self._voiced_run = 0
            return None

        self._utt.append(w)
        if len(self._utt) * WINDOW / SAMPLE_RATE >= self.max_utterance_s:
            return self._end()
        if p >= self.neg_threshold:
            resumed = self._paused
            if self._silence_run >= 3 and p >= self.threshold:
                self.pauses_ms.append(self._silence_run * WINDOW_MS)
            self._silence_run = 0
            if p >= self.threshold:
                self._last_voiced = (t_end, c_end)
            if resumed:
                self._paused = False
                return self._event("resume")
            return None
        self._silence_run += 1
        sil_ms = self._silence_run * WINDOW_MS
        if sil_ms >= self.min_silence_ms:
            return self._end()
        if self.pause_ms and not self._paused and sil_ms >= self.pause_ms:
            self._paused = True
            return self._event("pause", self.current_utterance())
        return None

    def _end(self) -> VADEvent:
        ev = self._event("speech_end", self.current_utterance())
        self._ended_at_samples = self._samples_seen
        self.in_speech = False
        self._voiced_run = 0
        self._paused = False
        self._utt = []
        self._preroll.clear()
        return ev

    def current_utterance(self) -> np.ndarray:
        """Audio captured so far for the in-progress utterance."""
        return np.concatenate(self._utt) if self._utt else np.zeros(0, np.float32)

    def utterance_windows(self) -> int:
        return len(self._utt)

    def utterance_since(self, n_windows: int) -> np.ndarray:
        """Audio of the in-progress utterance after the first ``n_windows`` windows."""
        tail = self._utt[n_windows:]
        return np.concatenate(tail) if tail else np.zeros(0, np.float32)
