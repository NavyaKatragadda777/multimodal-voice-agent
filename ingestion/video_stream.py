"""Webcam video ingestion.

The browser grabs webcam frames into a canvas, JPEG-encodes them and sends
them over the WebSocket. Frames are pushed into a small bounded queue; when
the consumer falls behind, the *oldest* frame is dropped so the pipeline always
works on fresh video and never builds latency. JPEG decoding and feature
extraction run in a worker thread so they never block the event loop.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from vision.frame_filter import FrameDecision, FrameFilter

log = logging.getLogger(__name__)

JPEG_MAGIC = b"\xff\xd8"


@dataclass
class VideoStats:
    received: int = 0
    dropped_queue: int = 0
    malformed: int = 0
    bytes: int = 0

    def as_dict(self) -> dict:
        return {"received": self.received, "dropped_queue": self.dropped_queue,
                "malformed": self.malformed, "bytes": self.bytes}


@dataclass
class VideoIngestor:
    frame_filter: FrameFilter
    queue_size: int = 2
    on_decision: Optional[Callable[[FrameDecision], Awaitable[None]]] = None
    stats: VideoStats = field(default_factory=VideoStats)

    def __post_init__(self) -> None:
        self._q: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=max(1, self.queue_size))
        self._task: Optional[asyncio.Task] = None

    def push(self, jpeg: bytes) -> bool:
        """Non-blocking enqueue; drops the oldest frame when full."""
        self.stats.received += 1
        self.stats.bytes += len(jpeg)
        if not jpeg.startswith(JPEG_MAGIC):
            self.stats.malformed += 1
            return False
        if self._q.full():
            try:
                self._q.get_nowait()
                self.stats.dropped_queue += 1
            except asyncio.QueueEmpty:  # pragma: no cover
                pass
        self._q.put_nowait((jpeg, time.perf_counter()))
        return True

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="video-ingest")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run(self) -> None:
        while True:
            jpeg, t = await self._q.get()
            try:
                decision = await asyncio.to_thread(self.frame_filter.process, jpeg, t)
                if self.on_decision:
                    await self.on_decision(decision)
            except asyncio.CancelledError:
                raise
            except Exception:  # never let one bad frame kill ingestion
                log.exception("frame processing failed")
