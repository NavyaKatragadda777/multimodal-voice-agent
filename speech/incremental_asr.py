"""Incremental (segment-cached) transcription for non-streaming ASR models.

Profiling showed offline ASR cost grows with utterance length (Moonshine-tiny on
2 vCPUs: 1 s → 75 ms, 3 s → 138 ms, 5 s → 196 ms, 8 s → 353 ms), and that this
cost is on the critical path of every speculative turn.

Utterances are cut only inside *real* silences:
* the audio up to a pause whose speculative turn was discarded because the
  user resumed (its transcript already exists, so caching it is free); and
* long-running speech, at a short in-utterance silence, transcribed in the
  background while the user keeps talking.

At the next pause only the uncached tail is transcribed and joined to the cached
text. Cuts lie in silence, so no word is split. ``tests/test_incremental_asr.py``
measures the accuracy cost against whole-utterance decoding.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from speech.asr import ASRClient, ASRResult

log = logging.getLogger(__name__)
SR = 16000


@dataclass
class Segment:
    end: int  # sample index (exclusive) within the utterance
    text: str


def join_segments(parts: list[str]) -> str:
    """Join segment transcripts produced at non-final pauses.

    The model punctuates every fragment as if complete ("I would like to order.").
    A cut at a pause the user talked through is not a sentence end, so a trailing
    period (not ? or !) is dropped and the next fragment's capital is lowered,
    except for "I" and contractions of it.
    """
    out: list[str] = []
    for i, p in enumerate(t.strip() for t in parts if t and t.strip()):
        if out:
            prev = out[-1]
            if prev.endswith(".") and not prev.endswith(".."):
                out[-1] = prev[:-1]
            if not re.match(r"^I(\b|')", p):
                p = p[:1].lower() + p[1:]
        out.append(p)
    return " ".join(out)


@dataclass
class IncrementalTranscriber:
    asr: ASRClient
    min_background_s: float = 3.0  # transcribe ahead once this much uncached speech piles up
    bg_wait_s: float = 0.3  # max wait for a running background decode at the pause
    segments: list[Segment] = field(default_factory=list)
    reused_samples: int = 0
    background_runs: int = 0
    _bg: Optional[asyncio.Task] = field(default=None, init=False)

    @property
    def cached_end(self) -> int:
        return self.segments[-1].end if self.segments else 0

    def reset(self) -> None:
        if self._bg and not self._bg.done():
            self._bg.cancel()
        self._bg = None
        self.segments.clear()

    def cache(self, end: int, text: str) -> None:
        """Record a transcript for utterance[cached_end:end] (cut at a silence)."""
        if end > self.cached_end:
            self.segments.append(Segment(end, text))

    def maybe_background(self, utterance: np.ndarray) -> None:
        """Call at a short in-utterance silence: transcribe ahead if a long tail is pending."""
        end = len(utterance)
        if (end - self.cached_end) / SR < self.min_background_s or (self._bg and not self._bg.done()):
            return
        start = self.cached_end
        audio = utterance[start:end].copy()

        async def run() -> None:
            try:
                r = await self.asr.transcribe(audio)
                if self.cached_end == start:  # still contiguous (no reset meanwhile)
                    self.cache(end, r.text)
                    self.background_runs += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # background work must never break the turn
                log.debug("background ASR failed: %s", exc)

        self._bg = asyncio.create_task(run(), name="asr-background")

    async def transcribe(self, utterance: np.ndarray) -> ASRResult:
        """Transcribe the uncached tail only; joins with cached segment text."""
        t0 = time.perf_counter()
        if self._bg and not self._bg.done():
            # Finishing the running background decode is cheaper than re-decoding the same
            # audio in parallel on the same cores (measured: parallel re-decode caused the
            # long-utterance p95 outliers). Bounded wait.
            try:
                await asyncio.wait_for(asyncio.shield(self._bg), self.bg_wait_s)
            except (asyncio.TimeoutError, Exception):
                pass
        start = self.cached_end if self.cached_end <= len(utterance) else 0
        tail = utterance[start:]
        res = await self.asr.transcribe(tail)
        self.reused_samples += start
        text = join_segments([s.text for s in self.segments if s.end <= start] + [res.text]) \
            if start else res.text
        out = ASRResult(text, (time.perf_counter() - t0) * 1000, res.provider, res.fallback)
        out.tail_s = len(tail) / SR  # type: ignore[attr-defined]
        out.reused_s = start / SR  # type: ignore[attr-defined]
        return out
