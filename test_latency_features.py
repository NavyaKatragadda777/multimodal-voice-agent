"""Latency features: first-phrase time cap, TTS opener cache."""
from __future__ import annotations

import asyncio
import time

from inference.conversation import PhraseChunker
from inference.llm_client import MockLLM
from inference.providers import build_providers
from session import Session
from speech.tts import CachedTTS, MockTTS
from tests.conftest import FakeSocket, mock_settings


def test_force_first_cuts_at_word_boundary():
    ch = PhraseChunker(first_words=8)
    assert ch.feed("Well I think tha") == []
    assert ch.force_first(3) == "Well I think"
    assert ch.first_emitted and ch.force_first(3) is None
    ch2 = PhraseChunker(first_words=8)
    ch2.feed("Well I")
    assert ch2.force_first(3) is None  # too few complete words


async def test_cached_tts_serves_repeat_without_synthesis():
    inner = MockTTS(first_chunk_ms=80)
    tts = CachedTTS(inner, max_words=4)
    t0 = time.perf_counter()
    a = b"".join([c async for c in tts.stream("Sure.")])
    t1 = time.perf_counter()
    b = b"".join([c async for c in tts.stream("  sure. ")])
    t2 = time.perf_counter()
    assert a == b and tts.hits == 1 and tts.misses == 1
    assert (t2 - t1) < 0.01 < (t1 - t0)
    long = "this phrase has far too many words to cache"
    _ = [c async for c in tts.stream(long)]
    assert tts.misses == 1 and len(tts._cache) == 1  # long phrases bypass the cache


async def test_slow_llm_does_not_hold_first_audio():
    s = mock_settings(tts_first_phrase_words=8, first_phrase_max_wait_ms=100)
    p = await build_providers(s, warmup=False)
    p.llm.primary = MockLLM(ttft_ms=20, token_ms=80)  # 80 ms per token: 8 words would take 640 ms
    p.llm.primary.info = p.mock_llm.info
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    await sess.handle_text('{"type":"text","text":"hello"}')
    m = (await sock.wait_for("turn_end", timeout=15))["metrics"]
    # first phrase forced after ~100 ms + 3 words, not after 8 words (~640 ms)
    assert m["first_phrase_ms"] < 450, m["first_phrase_ms"]
    await sess.close()
