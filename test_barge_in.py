"""Barge-in / cancellation tests (unit + session level)."""
from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from benchmarks.fixtures import chunks, silence, synth_speech, to_pcm16
from inference.providers import build_providers
from interruption.barge_in import CancelToken, TurnManager, TurnState
from session import MSG_AUDIO, Session
from speech.audio_streamer import unpack_chunk
from tests.conftest import FakeSocket, mock_settings, needs_espeak


def test_cancel_token():
    tok = CancelToken()
    assert not tok.cancelled
    tok.cancel("x")
    tok.cancel("y")  # idempotent
    assert tok.cancelled and tok.reason == "x" and tok.t is not None


async def test_turn_manager_cancels_tasks_quickly():
    tm = TurnManager()
    turn = tm.new_turn()
    turn.state = TurnState.SPEAKING

    async def forever():
        await asyncio.sleep(3600)

    turn.tasks += [asyncio.create_task(forever()) for _ in range(3)]
    await asyncio.sleep(0)
    notified = []

    async def notify(t):
        notified.append(t.id)

    m = await tm.interrupt("test", voiced_onset_t=time.perf_counter() - 0.05, notify=notify)
    assert notified == [turn.id]
    assert all(t.done() for t in turn.tasks)
    assert m.generation_cancel_ms < 50 and m.was_speaking
    assert 45 <= m.detection_ms < 200
    assert turn.state == TurnState.CANCELLED and not tm.assistant_active


async def test_interrupt_when_idle_is_noop():
    tm = TurnManager()
    assert await tm.interrupt("x") is None
    t = tm.new_turn()
    t.state = TurnState.DONE
    assert await tm.interrupt("x") is None


async def _session(**over):
    s = mock_settings(**over)
    p = await build_providers(s, warmup=False)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    return sess, sock, p


async def feed(sess: Session, audio: np.ndarray, realtime: bool = False, ms: int = 32):
    for c in chunks(audio, ms):
        await sess.handle_bytes(bytes([MSG_AUDIO]) + to_pcm16(c))
        await asyncio.sleep(ms / 1000 if realtime else 0)


@needs_espeak
async def test_barge_in_stops_audio_and_no_stale_chunks():
    sess, sock, p = await _session(mock_llm_token_ms=30)  # long, slow answer
    p.mock_tts.speedup = 1.0  # real-time pacing so the turn is still speaking
    await sess.handle_text('{"type":"text","text":"Tell me a long story please"}')
    await sock.wait_for("first_audio")
    turn_id = sock.of("turn_start")[0]["turn_id"]
    await asyncio.sleep(0.1)
    speech = np.concatenate([synth_speech("Wait, stop, stop."), silence(0.6)])
    await feed(sess, speech, realtime=True)
    intr = await sock.wait_for("interrupt")
    assert intr["turn_id"] == turn_id
    t_intr = next(t for t, e in sock.events if e["type"] == "interrupt")
    await asyncio.sleep(0.3)
    late = [b for t, b in sock.audio if t > t_intr and unpack_chunk(b)[0] == turn_id]
    assert late == [], "audio for a cancelled turn was sent after the interrupt"
    m = await sock.wait_for("interrupt_metrics")
    assert m["chunks_after_cancel"] == 0
    assert m["generation_cancel_ms"] < 150
    assert m["detection_ms"] is not None and m["detection_ms"] < 300
    # barge-in 0.1 s after the reply started => treated as a continuation (merge)
    assert sock.of("turn_merged")[0]["turn_id"] == turn_id
    assert not [m for m in sess.conv.history if m.turn_id == turn_id]
    await sess.close()


@needs_espeak
async def test_multiple_turns_after_interrupt():
    sess, sock, p = await _session(merge_window_s=0.0)
    sess.p.mock_asr.script.extend(["first question", "second question"])
    utt = np.concatenate([silence(0.3), synth_speech("Hello there assistant."), silence(0.7)])
    await feed(sess, utt)
    await sock.wait_for("turn_end", timeout=10)
    await feed(sess, utt)
    end2 = await sock.wait_for("turn_end", timeout=10, n=2)
    assert end2["turn_id"] == 2
    users = [m.content for m in sess.conv.history if m.role == "user"]
    assert users == ["first question", "second question"]
    await sess.close()


async def test_text_input_interrupts_active_turn():
    sess, sock, p = await _session(mock_llm_token_ms=30)
    await sess.handle_text('{"type":"text","text":"one"}')
    await sock.wait_for("first_audio")
    await sess.handle_text('{"type":"text","text":"two"}')
    intr = await sock.wait_for("interrupt")
    assert intr["turn_id"] == 1
    end = await sock.wait_for("turn_end", timeout=10)
    assert end["turn_id"] == 2
    await sess.close()


async def test_manual_interrupt_message():
    sess, sock, p = await _session(mock_llm_token_ms=30)
    await sess.handle_text('{"type":"text","text":"talk"}')
    await sock.wait_for("first_audio")
    await sess.handle_text('{"type":"interrupt"}')
    m = await sock.wait_for("interrupt_metrics")
    assert m["reason"] == "manual" and m["generation_cancel_ms"] < 150
    assert not sess.turns.assistant_active
    await sess.close()


@needs_espeak
async def test_barge_in_during_client_playback_after_generation_finished():
    """TTS usually runs faster than real time: generation can finish while the
    browser is still playing. Barge-in must still work in that window."""
    sess, sock, p = await _session()
    p.mock_tts.speedup = 100.0  # all audio is sent almost instantly
    await sess.handle_text('{"type":"text","text":"say something long"}')
    end = await sock.wait_for("turn_end")
    assert sess.turns.assistant_active, "turn must stay active during playback"
    await feed(sess, np.concatenate([synth_speech("Stop please."), silence(0.6)]), realtime=True)
    intr = await sock.wait_for("interrupt")
    assert intr["turn_id"] == end["turn_id"]
    await sess.close()


async def test_playback_done_after_estimated_playback():
    sess, sock, p = await _session()
    p.mock_tts.speedup = 100.0
    await sess.handle_text('{"type":"text","text":"x"}')
    await sock.wait_for("turn_end")
    turn = sess.turns.current
    done = await sock.wait_for("playback_done", timeout=60)
    assert done["turn_id"] == turn.id and not sess.turns.assistant_active
    assert turn.audio_s > 1.0
    await sess.close()


@needs_espeak
async def test_late_barge_in_keeps_interrupted_reply_in_history():
    sess, sock, p = await _session(merge_window_s=0.0, mock_llm_token_ms=30)
    p.mock_tts.speedup = 1.0
    await sess.handle_text('{"type":"text","text":"Tell me a long story please"}')
    await sock.wait_for("first_audio")
    turn_id = sock.of("turn_start")[0]["turn_id"]
    await feed(sess, np.concatenate([synth_speech("Wait, stop."), silence(0.6)]), realtime=True)
    await sock.wait_for("interrupt_metrics")
    cut = [m for m in sess.conv.history if m.role == "assistant" and m.turn_id == turn_id]
    assert cut and cut[0].interrupted and not sock.of("turn_merged")
    await sess.close()


@needs_espeak
async def test_continuation_merge_after_false_endpoint():
    """A hesitation cut by the endpoint, then quick resumed speech: one merged question."""
    sess, sock, p = await _session(mock_llm_token_ms=30, speculative_turns=False)
    p.mock_tts.speedup = 1.0
    p.mock_asr.script.extend(["I would like to order", "a large pizza"])
    await feed(sess, np.concatenate([silence(0.3), synth_speech("I would like to order"), silence(0.6)]),
               realtime=True)
    await sock.wait_for("first_audio", timeout=10)
    await feed(sess, np.concatenate([synth_speech("a large pizza"), silence(0.7)]), realtime=True)
    await sock.wait_for("turn_merged")
    end = await sock.wait_for("turn_end", timeout=10, n=1)
    users = [m.content for m in sess.conv.history if m.role == "user"]
    assert users == ["I would like to order a large pizza"], users
    await sess.close()
