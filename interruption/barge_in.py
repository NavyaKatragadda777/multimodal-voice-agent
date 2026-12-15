"""Barge-in / interruption control.

Race-free cancellation is built from three pieces:

* ``CancelToken``  - a per-turn flag every producer checks before emitting.
* ``Turn``         - a monotonically increasing turn id plus the asyncio tasks
                     (ASR, LLM, TTS, sender) that belong to that turn.
* ``TurnManager``  - owns the active turn. ``interrupt()`` flips the token
                     first (so no further chunk can be sent, even by code that
                     has not yet observed the cancellation), notifies the
                     client, then cancels and awaits the tasks.

Every outbound audio chunk carries its turn id; the browser discards chunks
whose turn id is not the current one, so a chunk already in flight on the
network can never be played after an interruption.
"""
from __future__ import annotations

import asyncio
import enum
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

log = logging.getLogger(__name__)


class CancelToken:
    __slots__ = ("_cancelled", "reason", "t", "_event")

    def __init__(self) -> None:
        self._cancelled = False
        self.reason = ""
        self.t: Optional[float] = None
        self._event: Optional[asyncio.Event] = None

    def cancel(self, reason: str = "") -> None:
        if not self._cancelled:
            self._cancelled = True
            self.reason = reason
            self.t = time.perf_counter()
            if self._event:
                self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    async def wait(self) -> None:
        if self._event is None:
            self._event = asyncio.Event()
            if self._cancelled:
                self._event.set()
        await self._event.wait()


class TurnState(str, enum.Enum):
    THINKING = "thinking"  # ASR / LLM running, no audio yet
    SPEAKING = "speaking"  # audio chunks are being emitted
    DONE = "done"
    CANCELLED = "cancelled"


@dataclass
class Turn:
    id: int
    token: CancelToken = field(default_factory=CancelToken)
    state: TurnState = TurnState.THINKING
    tasks: list[asyncio.Task] = field(default_factory=list)
    started_t: float = field(default_factory=time.perf_counter)
    first_audio_t: Optional[float] = None
    chunks_sent: int = 0
    audio_s: float = 0.0  # seconds of audio sent (to estimate client playback end)
    chunks_after_cancel: int = 0  # must stay 0: proves no stale audio leaves the server
    speculative: bool = False  # started at a short pause, before the endpoint was confirmed
    released: asyncio.Event = field(default_factory=asyncio.Event)  # output gate
    pending: list = field(default_factory=list)  # messages held while not released
    user_text: str = ""
    released_t: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.speculative:
            self.released.set()
            self.released_t = self.started_t

    @property
    def active(self) -> bool:
        return self.state in (TurnState.THINKING, TurnState.SPEAKING)

    @property
    def audible(self) -> bool:
        """Active and released, so the user may be hearing it (barge-in applies)."""
        return self.active and self.released.is_set()


@dataclass
class InterruptionMetrics:
    turn_id: int
    reason: str
    voiced_onset_t: Optional[float]  # first voiced window of the new speech
    detected_t: float  # barge-in decision
    token_cancel_t: float  # producers can no longer emit
    notify_sent_t: Optional[float]  # interrupt message handed to the socket
    tasks_cancelled_t: float  # all turn tasks finished
    was_speaking: bool

    @property
    def detection_ms(self) -> Optional[float]:
        if self.voiced_onset_t is None:
            return None
        return (self.detected_t - self.voiced_onset_t) * 1000

    @property
    def generation_cancel_ms(self) -> float:
        return (self.tasks_cancelled_t - self.detected_t) * 1000

    @property
    def notify_ms(self) -> Optional[float]:
        return None if self.notify_sent_t is None else (self.notify_sent_t - self.detected_t) * 1000

    @property
    def server_total_ms(self) -> float:
        start = self.voiced_onset_t if self.voiced_onset_t is not None else self.detected_t
        return (self.tasks_cancelled_t - start) * 1000

    def as_dict(self) -> dict:
        r = lambda v: None if v is None else round(v, 3)  # noqa: E731
        return {
            "turn_id": self.turn_id,
            "reason": self.reason,
            "was_speaking": self.was_speaking,
            "detection_ms": r(self.detection_ms),
            "notify_ms": r(self.notify_ms),
            "generation_cancel_ms": r(self.generation_cancel_ms),
            "server_total_ms": r(self.server_total_ms),
        }


class TurnManager:
    def __init__(self, cancel_timeout_s: float = 0.5) -> None:
        self._next_id = 1
        self.current: Optional[Turn] = None
        self._turns: list[Turn] = []  # every turn that may still own running tasks
        self.cancel_timeout_s = cancel_timeout_s
        self.history: list[InterruptionMetrics] = []

    def new_turn(self, speculative: bool = False) -> Turn:
        turn = Turn(id=self._next_id, speculative=speculative)
        self._next_id += 1
        self.current = turn
        self._turns = [t for t in self._turns if any(not x.done() for x in t.tasks)]
        self._turns.append(turn)
        return turn

    def cancel_tokens(self, reason: str) -> None:
        """Synchronously gate every turn: no producer may emit after this returns."""
        for t in self._turns:
            t.token.cancel(reason)
            if t.active:
                t.state = TurnState.CANCELLED

    async def cancel_all(self, reason: str = "shutdown") -> int:
        """Cancel and await the tasks of *all* turns (not only the current one).
        Returns the number of tasks still running after the timeout (0 normally)."""
        self.cancel_tokens(reason)
        me = asyncio.current_task()
        pending = [x for t in self._turns for x in t.tasks if not x.done() and x is not me]
        for x in pending:
            x.cancel()
        still: set = set()
        if pending:
            _, still = await asyncio.wait(pending, timeout=self.cancel_timeout_s)
            if still:
                log.warning("%d turn task(s) did not cancel within %.0f ms", len(still),
                            self.cancel_timeout_s * 1000)
        return len(still)

    def is_current(self, turn: Turn) -> bool:
        return self.current is turn and not turn.token.cancelled

    @property
    def assistant_active(self) -> bool:
        """True while a released turn is thinking or (possibly) audible."""
        return self.current is not None and self.current.audible

    async def discard_speculative(self, reason: str = "speculation_cancelled") -> Optional[Turn]:
        """Silently cancel an unreleased speculative turn (nothing reached the client)."""
        turn = self.current
        if turn is None or not turn.speculative or turn.released.is_set() or not turn.active:
            return None
        turn.token.cancel(reason)
        turn.state = TurnState.CANCELLED
        pending = [t for t in turn.tasks if not t.done() and t is not asyncio.current_task()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.wait(pending, timeout=self.cancel_timeout_s)
        return turn

    async def interrupt(
        self,
        reason: str,
        voiced_onset_t: Optional[float] = None,
        notify: Optional[Callable[[Turn], Awaitable[None]]] = None,
    ) -> Optional[InterruptionMetrics]:
        turn = self.current
        if turn is None or not turn.active:
            return None
        detected = time.perf_counter()
        was_speaking = turn.state == TurnState.SPEAKING
        turn.token.cancel(reason)  # 1. gate all producers immediately
        token_t = time.perf_counter()
        turn.state = TurnState.CANCELLED
        notify_t = None
        if notify is not None:  # 2. tell the browser to flush playback ASAP
            try:
                await notify(turn)
                notify_t = time.perf_counter()
            except Exception:
                log.warning("failed to notify client of interruption", exc_info=True)
        current = asyncio.current_task()
        pending = [t for t in turn.tasks if not t.done() and t is not current]
        for t in pending:  # 3. cancel the generation / synthesis tasks
            t.cancel()
        if pending:
            done, still = await asyncio.wait(pending, timeout=self.cancel_timeout_s)
            if still:
                log.warning("turn %s: %d task(s) did not cancel within %.0f ms",
                            turn.id, len(still), self.cancel_timeout_s * 1000)
        m = InterruptionMetrics(turn.id, reason, voiced_onset_t, detected, token_t,
                                notify_t, time.perf_counter(), was_speaking)
        self.history.append(m)
        return m

    async def shutdown(self) -> None:
        await self.cancel_all("shutdown")
