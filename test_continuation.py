"""Utterance boundaries: when a new utterance is (and is not) merged with the previous.

Bug reproduced (v4): any barge-in while the reply had not started yet was merged,
regardless of how long the user had been silent. With a slow model on the Mac the
assistant "thinks" for seconds, so a separate second question was glued onto the
first ("continuation detected" on almost every turn). The carried words also never
expired and could attach to a much later, unrelated turn.
"""
from __future__ import annotations

import asyncio
import json
import time

import numpy as np

from benchmarks.fixtures import silence, synth_speech
from inference.providers import build_providers
from session import Session
from tests.conftest import FakeSocket, mock_settings, needs_espeak
from tests.test_barge_in import feed


async def _session(**over):
    s = mock_settings(**over)
    p = await build_providers(s, warmup=False)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    return sess, sock, p


def users(sess):
    return [m.content for m in sess.conv.history if m.role == "user"]


@needs_espeak
async def test_separate_question_while_model_is_still_thinking_is_not_merged():
    # slow model: no reply audio for 6 s; the user asks something else after a 2.5 s pause
    sess, sock, p = await _session(mock_llm_ttft_ms=6000, speculative_turns=False, merge_window_s=2.0)
    p.mock_asr.script.extend(["What is two plus two?", "What am I holding?"])
    await feed(sess, np.concatenate([silence(0.3), synth_speech("What is two plus two?"), silence(0.7)]),
               realtime=True)
    await sock.wait_for("turn_start")
    await feed(sess, silence(2.5), realtime=True)
    await feed(sess, np.concatenate([synth_speech("What am I holding?"), silence(0.8)]), realtime=True)
    intr = await sock.wait_for("interrupt", timeout=10)
    assert intr["turn_id"] == 1
    t0 = time.time()
    while len(users(sess)) < 2 and time.time() - t0 < 10:
        await asyncio.sleep(0.05)
    assert not sock.of("turn_merged")
    assert users(sess)[-1] == "What am I holding?", users(sess)
    assert sess.merge_stats["not_merged_gap"] == 1 and sess.merge_stats["merged"] == 0
    await sess.close()


@needs_espeak
async def test_quick_resume_while_thinking_is_still_merged():
    # a hesitation the endpoint cut: speech resumes 0.3 s after the endpoint fired
    sess, sock, p = await _session(mock_llm_ttft_ms=6000, speculative_turns=False, merge_window_s=2.0)
    p.mock_asr.script.extend(["I would like to order", "a large pizza"])
    await feed(sess, np.concatenate([silence(0.3), synth_speech("I would like to order"), silence(0.7)]),
               realtime=True)
    await sock.wait_for("turn_start")
    await feed(sess, np.concatenate([silence(0.3), synth_speech("a large pizza"), silence(0.8)]), realtime=True)
    merged = await sock.wait_for("turn_merged", timeout=10)
    assert merged["gap_ms"] <= 2000
    t0 = time.time()
    while not users(sess) and time.time() - t0 < 10:
        await asyncio.sleep(0.05)
    assert users(sess) == ["I would like to order a large pizza"]
    await sess.close()


async def test_carried_words_never_join_a_typed_message():
    sess, sock, p = await _session()
    sess._carry_text, sess._carry_until = "I would like to order", time.perf_counter() + 30
    await sess.handle_text(json.dumps({"type": "text", "text": "What time is it?"}))
    await sock.wait_for("turn_end", timeout=10)
    assert users(sess) == ["What time is it?"]
    assert sess._carry_text == "" and sess.merge_stats["carry_dropped"] == 1
    await sess.close()


async def test_carried_words_expire():
    sess, sock, p = await _session()

    class T:  # a released voice turn
        released = asyncio.Event()
    T.released.set()
    sess._carry_text, sess._carry_until = "old words", time.perf_counter() - 1
    assert sess._take_carry("voice", T()) == ""
    sess._carry_text, sess._carry_until = "recent words", time.perf_counter() + 5
    assert sess._take_carry("voice", T()) == "recent words" and sess._carry_text == ""
    await sess.close()


async def test_speculative_turn_keeps_carry_until_released():
    """A speculative turn may be discarded and restarted: it must not consume the carry."""
    sess, sock, p = await _session()

    class Spec:
        released = asyncio.Event()  # not set: speculative, held
    sess._carry_text, sess._carry_until = "I would like", time.perf_counter() + 5
    spec = Spec()
    assert sess._take_carry("voice", spec) == "I would like"
    assert sess._carry_text == "I would like"  # still available to a restarted turn
    await sess.close()


@needs_espeak
async def test_long_gap_merges_do_not_pin_the_endpoint_at_its_maximum():
    """Each merge used to teach its whole gap to the adaptive endpoint: after five
    multi-second gaps the endpoint sat at ENDPOINT_MAX_MS (900 ms) for good."""
    sess, sock, p = await _session(mock_llm_ttft_ms=6000, speculative_turns=False, merge_window_s=2.0)
    assert sess.endpoint.initial(sess.vad.pauses_ms).reason == "base"
    p.mock_asr.script.extend([f"part {i}" for i in range(20)])
    phrase = synth_speech("I would like to order")
    for i in range(6):  # each new phrase resumes ~1.5 s after the previous one ended (incl. synth padding)
        await feed(sess, np.concatenate([phrase, silence(0.6)]), realtime=True)
        await feed(sess, silence(0.5), realtime=True)
    await asyncio.sleep(0.2)
    assert sess.merge_stats["merged"] >= 4, sess.merge_stats  # the scenario really merged
    learned = list(sess.vad.pauses_ms)
    assert all(x <= sess.s.endpoint_max_ms for x in learned), learned
    assert sess.endpoint.initial(sess.vad.pauses_ms).endpoint_ms < sess.s.endpoint_max_ms
    await sess.close()


@needs_espeak
async def test_assistant_echo_is_not_merged_or_answered_as_user_speech():
    """Reported: "Hello" -> reply "Hello" -> transcript "Hello. Hello.": the microphone
    picked up the reply (laptop speakers) and it was merged into the user's turn."""
    sess, sock, p = await _session(mock_llm_token_ms=30, speculative_turns=False)
    p.mock_tts.speedup = 1.0
    p.mock_asr.script.extend(["Hello.", "I heard hello"])  # 2nd = the reply coming back
    await feed(sess, np.concatenate([silence(0.3), synth_speech("Hello"), silence(0.7)]), realtime=True)
    await sock.wait_for("first_audio", timeout=10)
    await feed(sess, np.concatenate([synth_speech("I heard hello"), silence(0.8)]), realtime=True)
    echo = await sock.wait_for("echo_detected", timeout=10)
    assert echo["text"] == "I heard hello" and echo["interrupted_turn"] == 1
    t0 = time.time()
    while len(users(sess)) < 1 and time.time() - t0 < 10:
        await asyncio.sleep(0.05)
    assert users(sess) == ["Hello."], users(sess)  # never "Hello. I heard hello"
    assert sess.echo_stats["detected"] == 1
    await sess.close()


@needs_espeak
async def test_new_question_after_the_reply_was_audible_is_not_merged():
    sess, sock, p = await _session(mock_llm_token_ms=30, speculative_turns=False, merge_window_s=2.0,
                                   merge_max_heard_ms=600)
    p.mock_tts.speedup = 1.0
    p.mock_asr.script.extend(["What time is it?", "Tell me a joke."])
    await feed(sess, np.concatenate([silence(0.3), synth_speech("What time is it"), silence(0.6)]),
               realtime=True)
    await sock.wait_for("first_audio", timeout=10)
    await feed(sess, silence(0.8), realtime=True)  # the user listens, then asks something else
    await feed(sess, np.concatenate([synth_speech("Tell me a joke"), silence(0.8)]), realtime=True)
    await sock.wait_for("interrupt", timeout=10)
    t0 = time.time()
    while len(users(sess)) < 2 and time.time() - t0 < 10:
        await asyncio.sleep(0.05)
    assert not sock.of("turn_merged")
    assert users(sess)[-1] == "Tell me a joke.", users(sess)
    await sess.close()


def test_echo_matcher():
    from session import is_echo
    assert is_echo("Hello.", "Hello")
    assert is_echo("how can I assist", "Hello! How can I assist you today?")
    assert not is_echo("What is two plus two", "Hello! How can I assist you today?")
    assert not is_echo("stop", "Sure, the capital of France is Paris.")
    assert not is_echo("hello", "")  # nothing had been spoken
