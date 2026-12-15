"""Adaptive end-of-turn (endpoint) policy.

A fixed silence threshold trades latency against cutting the user off. This
policy picks the threshold per utterance from two independent signals:

1. **Speaker pause statistics.** Pauses inside utterances that were followed by
   more speech are, by definition, *not* turn ends. The endpoint is kept above
   the speaker's typical in-utterance pause (p90 + margin), clamped to
   [min_ms, max_ms]. Until enough pauses have been seen, ``base_ms`` is used.

2. **Quick resumes.** If the user starts speaking again shortly after an
   endpoint (< ``resume_window_ms``), that gap was a hesitation, not a turn end.
   The VAD records it as an in-utterance pause, so the threshold rises after
   each false cut instead of repeating it.

3. **Transcript cue** (available once the speculative ASR has run at the first
   short pause): text ending in a continuation word (``and``, ``the``, ``what``,
   ``um``, ...) or a comma means the user is probably not done, so ``max_ms``
   is used.

   A "final punctuation → shorten" rule was evaluated and **removed**.
   Moonshine and Whisper punctuate fragments ("I would like to order.") as if
   they were complete, and the rule raised false terminations
   (``benchmarks/endpoint_eval.py``).

The effect on false terminations is measured by
``benchmarks/endpoint_eval.py``; see TECHNICAL_REPORT.md.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

CONTINUATION = {
    "and", "but", "or", "so", "because", "the", "a", "an", "to", "of", "in", "on", "at", "for",
    "with", "my", "your", "is", "are", "was", "were", "that", "which", "who", "if", "then", "um",
    "uh", "er", "erm", "like", "about", "from", "into", "than", "as", "this", "these", "those",
    "i", "we", "you", "he", "she", "they", "it's", "i'm", "can", "could", "would", "should",
    "will", "what", "where", "when", "how", "why", "maybe", "also", "just", "very", "really",
}
_WORD = re.compile(r"[a-z']+")


@dataclass
class EndpointDecision:
    endpoint_ms: float
    reason: str


class EndpointPolicy:
    def __init__(self, mode: str = "adaptive", base_ms: float = 400, min_ms: float = 240,
                 max_ms: float = 900, margin_ms: float = 100, min_pauses: int = 5) -> None:
        self.mode = mode
        self.base_ms, self.min_ms, self.max_ms = base_ms, min_ms, max_ms
        self.margin_ms = margin_ms
        self.min_pauses = min_pauses

    def stats_floor(self, pauses_ms: Iterable[float]) -> Optional[float]:
        p = list(pauses_ms)
        if len(p) < self.min_pauses:
            return None
        return float(np.percentile(p, 90)) + self.margin_ms

    def initial(self, pauses_ms: Iterable[float] = ()) -> EndpointDecision:
        if self.mode == "fixed":
            return EndpointDecision(self.base_ms, "fixed")
        floor = self.stats_floor(pauses_ms)
        if floor is None:
            return EndpointDecision(self.base_ms, "base")
        return EndpointDecision(float(np.clip(floor, self.min_ms, self.max_ms)), "pause_stats")

    def with_transcript(self, text: str, pauses_ms: Iterable[float] = ()) -> EndpointDecision:
        if self.mode == "fixed":
            return EndpointDecision(self.base_ms, "fixed")
        t = (text or "").strip().lower()
        initial = self.initial(pauses_ms)
        if not t:
            return initial
        words = _WORD.findall(t)
        # Moonshine/Whisper punctuate fragments ("Can you tell me what?"), so the
        # continuation word is checked with punctuation ignored; a one-word reply
        # ("What?", "So?") is treated as complete.
        if t.endswith((",", "-", "...", "…")) or (len(words) > 1 and words[-1] in CONTINUATION):
            return EndpointDecision(self.max_ms, "continuation_cue")
        return initial
