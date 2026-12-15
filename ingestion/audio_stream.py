"""Microphone audio ingestion.

The browser captures microphone audio with an AudioWorklet, downsamples it to
16 kHz mono and sends little-endian PCM16 chunks over the WebSocket. This
module validates and decodes those chunks, tracks ingestion statistics and
keeps a bounded ring buffer of recent audio.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class AudioStats:
    chunks: int = 0
    samples: int = 0
    malformed: int = 0
    gaps: int = 0  # arrival gaps larger than expected (network stalls)
    max_gap_ms: float = 0.0
    first_t: float = 0.0
    last_t: float = 0.0

    @property
    def seconds(self) -> float:
        return self.samples / 16000

    def as_dict(self) -> dict:
        return {
            "chunks": self.chunks,
            "audio_seconds": round(self.seconds, 3),
            "malformed": self.malformed,
            "gaps": self.gaps,
            "max_gap_ms": round(self.max_gap_ms, 1),
        }


@dataclass
class AudioIngestor:
    sample_rate: int = 16000
    ring_seconds: float = 10.0
    gap_factor: float = 3.0  # a gap > gap_factor * chunk duration counts as stall
    stats: AudioStats = field(default_factory=AudioStats)

    def __post_init__(self) -> None:
        self._ring: deque[np.ndarray] = deque()
        self._ring_samples = 0

    @staticmethod
    def decode_pcm16(payload: bytes) -> np.ndarray:
        if len(payload) % 2:
            payload = payload[:-1]
        return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0

    def ingest(self, payload: bytes, now: float | None = None) -> np.ndarray:
        now = now if now is not None else time.perf_counter()
        if not payload or len(payload) % 2:
            self.stats.malformed += 1
            if not payload:
                return np.zeros(0, dtype=np.float32)
        samples = self.decode_pcm16(payload)
        if self.stats.chunks:
            gap = (now - self.stats.last_t) * 1000
            expected = len(samples) * 1000 / self.sample_rate
            if gap > self.gap_factor * max(expected, 1.0) and gap > 100:
                self.stats.gaps += 1
            self.stats.max_gap_ms = max(self.stats.max_gap_ms, gap)
        else:
            self.stats.first_t = now
        self.stats.last_t = now
        self.stats.chunks += 1
        self.stats.samples += len(samples)
        self._push(samples)
        return samples

    def _push(self, samples: np.ndarray) -> None:
        self._ring.append(samples)
        self._ring_samples += len(samples)
        limit = int(self.ring_seconds * self.sample_rate)
        while self._ring_samples > limit and self._ring:
            self._ring_samples -= len(self._ring.popleft())

    def recent(self, seconds: float) -> np.ndarray:
        if not self._ring:
            return np.zeros(0, dtype=np.float32)
        data = np.concatenate(list(self._ring))
        return data[-int(seconds * self.sample_rate):]
