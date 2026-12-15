"""Visual context management.

* Background captioning: whenever the frame filter keeps a new frame (scene
  change, or the rate limit allows), the VLM captions the selected frames.
  At the end of an utterance the newest caption is usually already cached,
  so the response pipeline does not wait on the VLM.
* Speculative refresh: ``refresh()`` is called at ``speech_start`` so the
  freshest frame is captioned while the user is still talking.
* Targeted questions: ``ask()`` sends the selected frames and the user's
  question to the VLM. It is used for visual questions when the LLM itself
  cannot take images.
* Honesty: without a VLM, or after VLM errors, the context says plainly that
  visual understanding is unavailable. It is never replaced by pixel heuristics.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from vision.frame_filter import FrameDecision, FrameFilter, KeptFrame
from inference.vlm_client import VLMClient, frame_to_data_uri

log = logging.getLogger(__name__)

UNAVAILABLE = "visual understanding unavailable (no vision model configured)"
NO_VIDEO = "no video available (camera off)"

_VISUAL_Q = re.compile(
    r"\b(see|seeing|look|looks|looking|visible|camera|picture|image|show|showing|holding|hold|"
    r"wearing|wear|shirt|colou?r|how many|count|person|people|behind me|in front|"
    r"on my|this|that thing|what is this|read|written|sign|screen|desk|table|room|"
    r"hand|hands|finger|fingers|thumb|raised|raising|gesture|gesturing|wave|waving|smil\w*|face|"
    r"glasses|hair|describe|around me|what am i|where am i|my \w+ look)\b", re.I)


def is_visual_question(text: str) -> bool:
    return bool(_VISUAL_Q.search(text or ""))


@dataclass
class VisualContext:
    caption: str
    available: bool = False
    frames: list[KeptFrame] = field(default_factory=list)
    caption_age_s: Optional[float] = None
    waited_ms: float = 0.0
    caption_frame_id: Optional[int] = None
    provider: str = ""
    answer: Optional[str] = None  # targeted VLM answer to the user's question, if requested
    answer_ms: Optional[float] = None
    caption_stale: bool = False  # caption made from a frame older than the turn window
    window: Optional[tuple[float, float]] = None  # turn window used to select frames

    def image_parts(self) -> list[dict]:
        return [{"type": "image_url", "image_url": {"url": frame_to_data_uri(f), "detail": "low"}}
                for f in self.frames]

    def prompt_text(self) -> str:
        if not self.available:
            return self.caption
        age = f" (captured {self.caption_age_s:.1f}s ago)" if self.caption_age_s is not None else ""
        s = f"{self.caption}{age}" + (" [may be outdated: described before the user spoke]"
                                     if self.caption_stale else "")
        if self.answer:
            s += f" | Vision model answer to the user's question: {self.answer}"
        return s


class VisualContextManager:
    """Background captioning plus turn-aligned context.

    When ``shared_with_llm`` is true the VLM runs on the same inference server as
    the LLM (typically one local Ollama model slot). Requests there are served one
    at a time, so a caption that is queued or running when the user's turn reaches
    the LLM delays the first token by the whole caption time (measured: 2-image
    captions at ~5 s/image made text-only turns wait ~9 s and visual turns ~20 s).
    In that mode the manager therefore:

    * schedules no caption while ``busy()`` is true (user speaking or a turn active),
    * cancels an in-flight caption when a turn starts (``preempt()``), which removes
      a queued caption from the server and stops its generation,
    * spaces captions so they occupy at most ``max_duty`` of the server's time,
    * starts a caption only after the conversation has been quiet for longer than a
      caption takes (a caption started just after a reply would still be prefilling
      when the user's next turn arrives: cancelling it cannot free the slot),
    * does not speculatively caption at speech start.

    In every mode caption errors back off exponentially, and a success restores
    availability (vision is never switched off for the rest of the session).
    """

    def __init__(self, frame_filter: FrameFilter, vlm: Optional[VLMClient],
                 min_interval_s: float = 1.5, max_frames: int = 2, max_error_streak: int = 3,
                 shared_with_llm: bool = False, max_duty: float = 0.33,
                 busy: Optional[Callable[[], bool]] = None, backoff_max_s: float = 60.0,
                 background: bool = True) -> None:
        self.filter = frame_filter
        # False: no background captions; frames are only given to a vision LLM on demand
        self.background = background
        self.llm_sees = False  # set by the session when the LLM itself accepts images
        self.vlm = vlm
        self.min_interval_s = min_interval_s
        self.max_frames = max_frames
        self.max_error_streak = max_error_streak
        self.shared_with_llm = shared_with_llm
        self.max_duty = min(max(max_duty, 0.05), 1.0)
        self.busy = busy or (lambda: False)
        self.backoff_max_s = backoff_max_s
        self._caption: Optional[str] = None
        self._caption_t: float = 0.0
        self._caption_frame_id: Optional[int] = None
        self._caption_frame_t: Optional[float] = None
        self._inflight: Optional[asyncio.Task] = None
        self._last_caption_s: float = 0.0  # duration of the last caption request
        self._last_attempt_end: float = 0.0
        self._retry_at: float = 0.0  # error backoff
        self._last_busy_t: float = 0.0  # last time the conversation was seen busy
        self._attempt_t0: float = 0.0
        self.captions_made = 0
        self.caption_ms_total = 0.0
        self.caption_errors = 0
        self.captions_preempted = 0
        self.captions_deferred = 0
        self.error_streak = 0
        self.last_error: Optional[str] = None

    @property
    def available(self) -> bool:
        return self.vlm is not None and self.error_streak < self.max_error_streak

    @property
    def status(self) -> str:
        if self.vlm is None:
            return "unavailable: no VLM configured"
        if self.error_streak >= self.max_error_streak:
            retry = max(0.0, self._retry_at - time.perf_counter())
            return f"unavailable: VLM errors ({self.last_error}); retrying in {retry:.0f}s"
        if not self.background:
            return f"available: frames go to the LLM for visual questions ({self.vlm.info.label})"
        return f"available: {self.vlm.info.label}" + (" (yields to conversation)"
                                                       if self.shared_with_llm else "")

    def interval_s(self) -> float:
        """Minimum spacing between caption starts."""
        if not self.shared_with_llm:
            return self.min_interval_s
        # captions busy <= max_duty of the time: idle gap >= dur * (1/duty - 1)
        return max(self.min_interval_s, self._last_caption_s * (1.0 / self.max_duty))

    def quiet_s(self) -> float:
        """Conversation idle time required before a caption may start (shared mode)."""
        return max(self.min_interval_s, 2.0 * self._last_caption_s)

    def stats(self) -> dict:
        return {"background": self.background, "captions": self.captions_made, "errors": self.caption_errors,
                "preempted": self.captions_preempted, "deferred": self.captions_deferred,
                "last_caption_ms": round(self._last_caption_s * 1000, 1),
                "interval_s": round(self.interval_s(), 2), "shared_with_llm": self.shared_with_llm}

    async def on_decision(self, d: FrameDecision) -> None:
        if not d.kept or self.vlm is None or not self.background:
            return
        due = (time.perf_counter() - self._caption_t) >= self.min_interval_s
        if d.frame and (d.frame.scene_change or due):
            self._schedule()

    def refresh(self) -> None:
        """Speculatively caption the newest frame (called at speech start).

        Skipped on a shared server: the caption would occupy the slot exactly when
        the user's turn is about to need it."""
        if self.shared_with_llm or not self.background:
            return
        latest = self.filter.buffer.latest()
        if self.vlm is not None and latest is not None and latest.id != self._caption_frame_id:
            self._schedule()

    def preempt(self) -> bool:
        """Cancel an in-flight caption so the conversation gets the server (shared mode)."""
        if not self.shared_with_llm or self._inflight is None or self._inflight.done():
            return False
        self._inflight.cancel()
        self.captions_preempted += 1
        return True

    def _schedule(self) -> None:
        if self._inflight and not self._inflight.done():
            return
        now = time.perf_counter()
        if now < self._retry_at:
            return
        if self.shared_with_llm:
            if self.busy():
                self._last_busy_t = now
                self.captions_deferred += 1
                return
            if self._last_busy_t and now - self._last_busy_t < self.quiet_s():
                self.captions_deferred += 1
                return
            if self._last_attempt_end and now - self._last_attempt_end < \
                    self.interval_s() - self._last_caption_s:
                return
        frames = self.filter.buffer.select_frames(self.max_frames)
        if frames:
            self._attempt_t0 = now
            self._inflight = asyncio.create_task(self._caption_frames(frames), name="vlm-caption")

    async def _caption_frames(self, frames: list[KeptFrame]) -> None:
        t0 = time.perf_counter()
        try:
            text = await self.vlm.describe(frames)  # type: ignore[union-attr]
        except asyncio.CancelledError:
            end = time.perf_counter()
            self._last_attempt_end = end
            # a preempted caption cost at least this long (the server may still be busy)
            self._last_caption_s = max(self._last_caption_s, end - t0)
            raise
        except Exception as exc:
            end = time.perf_counter()
            self._last_attempt_end = end
            self._last_caption_s = max(self._last_caption_s, end - t0)
            self.caption_errors += 1
            self.error_streak += 1
            self.last_error = str(exc)[:120]
            # Retry normally until vision is marked unavailable, then back off
            # exponentially (2 s, 4 s, ... up to backoff_max_s) instead of hammering
            # a server that is timing out; any later success restores availability.
            over = self.error_streak - self.max_error_streak
            backoff = 0.0 if over < 0 else min(self.backoff_max_s, 2.0 ** (over + 1))
            self._retry_at = end + backoff
            log.warning("VLM caption failed (%d in a row%s): %s", self.error_streak,
                        f", retry in {backoff:.0f}s" if backoff else "", exc)
            return
        end = time.perf_counter()
        self._last_attempt_end = end
        self._last_caption_s = end - t0
        self._retry_at = 0.0
        if self.error_streak >= self.max_error_streak:
            log.info("VLM recovered after %d errors", self.error_streak)
        self.error_streak = 0
        self.caption_ms_total += (end - t0) * 1000
        self.captions_made += 1
        self._caption = text
        self._caption_t = end
        self._caption_frame_id = frames[-1].id
        self._caption_frame_t = frames[-1].t

    async def get_context(self, wait_timeout_s: float = 0.15, t_start: Optional[float] = None,
                          t_end: Optional[float] = None, stale_s: float = 2.0) -> VisualContext:
        """Best available context for the turn window [t_start, t_end] (server clock),
        waiting briefly for an in-flight caption."""
        t0 = time.perf_counter()
        if self._inflight and not self._inflight.done() and wait_timeout_s > 0 \
                and not self.shared_with_llm:
            try:
                await asyncio.wait_for(asyncio.shield(self._inflight), wait_timeout_s)
            except (asyncio.TimeoutError, Exception):
                pass
        waited = (time.perf_counter() - t0) * 1000
        frames = self.filter.buffer.select_frames(self.max_frames, t_start, t_end)
        label = self.vlm.info.label if self.vlm else ""
        window = (t_start, t_end) if t_start is not None else None
        if not frames:
            return VisualContext(NO_VIDEO, False, [], None, waited, None, label, window=window)
        if self.vlm is None and self.llm_sees:  # no captioner, but the LLM gets frames itself
            return VisualContext("camera is on (the current frame is shown for visual questions)",
                                 False, frames, None, waited, None, label, window=window)
        if not self.available:
            return VisualContext(UNAVAILABLE if self.vlm is None else
                                 f"visual understanding unavailable ({self.last_error})",
                                 False, frames, None, waited, None, label, window=window)
        if self._caption is None:
            return VisualContext("camera is on; the vision model has not described it yet"
                                 if self.background else
                                 "camera is on (the current frame is shown for visual questions)",
                                 True, frames, None, waited, None, label, window=window)
        stale = bool(t_start is not None and self._caption_frame_t is not None
                     and self._caption_frame_t < t_start - stale_s
                     and any(f.t > self._caption_frame_t for f in frames))
        return VisualContext(self._caption, True, frames, time.perf_counter() - self._caption_t,
                             waited, self._caption_frame_id, label, caption_stale=stale, window=window)

    async def ask(self, ctx: VisualContext, question: str, timeout_s: float = 3.0) -> VisualContext:
        """Targeted VQA on the context's frames; on failure the context is unchanged."""
        if self.vlm is None or not ctx.frames:
            return ctx
        t0 = time.perf_counter()
        try:
            ctx.answer = await asyncio.wait_for(self.vlm.ask(ctx.frames, question), timeout_s)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("VLM question failed: %s", exc)
            self.last_error = str(exc)[:120]
        ctx.answer_ms = (time.perf_counter() - t0) * 1000
        return ctx

    async def close(self) -> None:
        if self._inflight and not self._inflight.done():
            self._inflight.cancel()
            try:
                await self._inflight
            except (asyncio.CancelledError, Exception):
                pass
