"""In-process benchmark harness: drives a real ``Session`` (real Silero VAD,
real frame filter, configured or mock models) through a fake socket."""
from __future__ import annotations

import asyncio
import os
import time
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.fixtures import chunks, scene_image, silence, synth_speech, to_pcm16  # noqa: E402
from config import Settings  # noqa: E402
from inference.providers import Providers, build_providers  # noqa: E402
from session import MSG_AUDIO, MSG_AUDIO_TS, MSG_VIDEO, Session  # noqa: E402

PROMPTS = [
    "What can you see in front of me right now?",
    "Can you describe the object I am holding?",
    "Give me a quick tip for staying focused today.",
    "Is the room bright enough for a video call?",
    "Tell me something interesting about octopuses.",
]


def bench_settings(mode: str) -> Settings:
    s = Settings.from_env()
    if mode == "mock":
        s.asr_provider = "mock"
        s.llm_provider = "mock"
        s.vlm_provider = os.getenv("BENCH_VLM", "none")
        s.tts_provider = os.getenv("BENCH_MOCK_TTS", "mock")
        s.llm_api_key = s.vlm_api_key = s.tts_api_key = s.asr_api_key = ""
    return s


class Sink:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.audio: list[tuple[int, bytes]] = []  # (events seen so far, frame)
        self._waiters: list[tuple[str, int, asyncio.Future]] = []

    async def send_text(self, s: str) -> None:
        import json
        self.events.append(json.loads(s))
        self._check()

    async def send_bytes(self, b: bytes) -> None:
        self.audio.append((len(self.events), b))

    def count(self, typ: str) -> int:
        return sum(1 for e in self.events if e["type"] == typ)

    def _check(self) -> None:
        for w in list(self._waiters):
            typ, n, fut = w
            if not fut.done() and self.count(typ) >= n:
                fut.set_result([e for e in self.events if e["type"] == typ][n - 1])
                self._waiters.remove(w)

    async def wait(self, typ: str, n: int, timeout: float = 30.0) -> dict:
        fut = asyncio.get_running_loop().create_future()
        self._waiters.append((typ, n, fut))
        self._check()
        return await asyncio.wait_for(fut, timeout)


async def make_session(s: Settings, p: Providers) -> tuple[Session, Sink]:
    sink = Sink()
    sess = Session(s, p, sink.send_text, sink.send_bytes)
    await sess.start()
    for i in range(3):  # give the vision pipeline something to look at
        sess.video.push(scene_image(i % 2, 0, seed=i))
    await asyncio.sleep(0.2)
    return sess, sink


async def feed(sess: Session, audio: np.ndarray, realtime: bool, ms: int = 32) -> None:
    """Feed audio like a browser: timestamped chunks on an absolute real-time schedule."""
    import struct
    t0 = time.perf_counter()
    for k, c in enumerate(chunks(audio, ms)):
        if realtime:
            await asyncio.sleep(max(0.0, t0 + (k + 1) * ms / 1000 - time.perf_counter()))
        cap = struct.pack("<d", time.perf_counter() * 1000)
        await sess.handle_bytes(bytes([MSG_AUDIO_TS]) + cap + to_pcm16(c))
        if not realtime:
            await asyncio.sleep(0)


def utterance(i: int) -> np.ndarray:
    if os.getenv("BENCH_LONG"):  # multi-phrase turns with 300 ms in-utterance pauses
        from benchmarks.incremental_asr_eval import SYNTH, synth_case
        audio, _ = synth_case(SYNTH[i % len(SYNTH)], gap=0.3)
        return np.concatenate([silence(0.3, seed=i), audio, silence(1.0, seed=i + 1)])
    sp = synth_speech(PROMPTS[i % len(PROMPTS)])
    if sp is None:
        raise SystemExit("espeak-ng is required to generate benchmark speech (apt install espeak-ng)")
    return np.concatenate([silence(0.3, seed=i), sp, silence(1.0, seed=i + 1)])


def provider_labels(p: Providers) -> dict:
    return p.labels()
