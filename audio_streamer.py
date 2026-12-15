"""Turn-tagged audio chunk transmission to the browser.

Binary frame layout (little-endian, 16-byte header, 4-byte aligned payload)::

    u8  type = 0x10   | 3 bytes pad | u32 turn_id | u32 seq | u32 sample_rate
    PCM16LE mono samples ...

``seq`` increases monotonically within a turn, so the browser can detect
reordering or loss; ``turn_id`` lets it discard audio from cancelled turns.
"""
from __future__ import annotations

import struct
import time
from typing import Awaitable, Callable

from interruption.barge_in import Turn, TurnState

AUDIO_TYPE = 0x10
HEADER = struct.Struct("<B3xIII")


def pack_chunk(turn_id: int, seq: int, sample_rate: int, pcm: bytes) -> bytes:
    return HEADER.pack(AUDIO_TYPE, turn_id, seq, sample_rate) + pcm


def unpack_chunk(frame: bytes) -> tuple[int, int, int, bytes]:
    typ, turn_id, seq, sr = HEADER.unpack_from(frame)
    if typ != AUDIO_TYPE:
        raise ValueError("not an audio frame")
    return turn_id, seq, sr, frame[HEADER.size:]


class AudioStreamer:
    def __init__(self, send: Callable[[bytes], Awaitable[None]], chunk_ms: int = 40,
                 first_chunk_ms: int = 10) -> None:
        self._send = send
        self.chunk_ms = chunk_ms
        self.first_chunk_ms = first_chunk_ms
        self._carry = b""
        self._seq = 0
        self._turn_id = -1

    def _reset_for(self, turn: Turn) -> None:
        if turn.id != self._turn_id:
            self._turn_id = turn.id
            self._carry = b""
            self._seq = 0

    async def feed(self, turn: Turn, pcm: bytes, sample_rate: int) -> None:
        self._reset_for(turn)
        self._carry += pcm
        while not turn.token.cancelled:
            ms = self.first_chunk_ms if self._seq == 0 else self.chunk_ms
            n = int(sample_rate * ms / 1000) * 2
            if len(self._carry) < n:
                break
            chunk, self._carry = self._carry[:n], self._carry[n:]
            await self._emit(turn, chunk, sample_rate)

    async def flush(self, turn: Turn, sample_rate: int) -> None:
        self._reset_for(turn)
        if self._carry and not turn.token.cancelled:
            chunk = self._carry[: len(self._carry) // 2 * 2]
            self._carry = b""
            if chunk:
                await self._emit(turn, chunk, sample_rate)

    async def _emit(self, turn: Turn, chunk: bytes, sample_rate: int) -> None:
        if not turn.released.is_set():  # speculative turn: hold audio until endpoint confirmed
            await turn.released.wait()
        if turn.token.cancelled:  # gate: never send audio for a cancelled turn
            return
        frame = pack_chunk(turn.id, self._seq, sample_rate, chunk)
        self._seq += 1
        await self._send(frame)
        if turn.token.cancelled:
            turn.chunks_after_cancel += 1  # was in flight when cancel landed
        turn.chunks_sent += 1
        turn.audio_s += len(chunk) / 2 / sample_rate
        if turn.first_audio_t is None:
            turn.first_audio_t = time.perf_counter()
            if turn.state == TurnState.THINKING:
                turn.state = TurnState.SPEAKING
