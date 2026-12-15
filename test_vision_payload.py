"""Camera frames reach the vision model exactly, and the prompt never contradicts them
(mock-provider integration: real session + fake Ollama server; no real VLM runs here)."""
from __future__ import annotations

import asyncio
import base64
import json

from benchmarks.fixtures import scene_image
from inference.providers import build_providers
from session import Session
from tests.conftest import FakeSocket, mock_settings
from tests.fake_ollama import Costs, FakeOllama


async def session_for(fo: FakeOllama, **over):
    base = dict(llm_provider="ollama", llm_base_url=fo.url, llm_model="qwen2.5vl:3b", llm_vision=True,
                vlm_provider="ollama", vlm_base_url=fo.url, vlm_model="qwen2.5vl:3b", health_interval_s=0)
    base.update(over)
    s = mock_settings(**base)
    p = await build_providers(s, warmup=False)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    return sess, sock


async def ask(sess, sock, text):
    n = len(sock.of("turn_end"))
    await sess.handle_text(json.dumps({"type": "text", "text": text}))
    await sock.wait_for("turn_end", timeout=15, n=n + 1)


def last_user(fo):
    body = [b for b in fo.bodies if b.get("stream")][-1]
    return body["messages"][-1]


async def push_frames(sess, n=6):
    sent = []
    for i in range(n):
        jpeg = scene_image(i % 3, 0, seed=i)
        sent.append(jpeg)
        sess.video.push(jpeg)
        await asyncio.sleep(0.15)
    await asyncio.sleep(0.3)
    return sent


async def test_visual_question_sends_a_real_camera_frame():
    with FakeOllama(Costs(image_s=0.05, prefill_s=0.02, token_s=0.002)) as fo:
        sess, sock = await session_for(fo)
        sent = await push_frames(sess)
        await ask(sess, sock, "How many fingers am I holding up?")
        msg = last_user(fo)
        await sess.close()
    imgs = msg.get("images") or []
    assert len(imgs) == 1
    jpeg = base64.b64decode(imgs[0])
    assert jpeg[:2] == b"\xff\xd8" and jpeg in sent  # byte-identical to a frame the camera sent
    assert "frame from the user's webcam is attached" in msg["content"]
    assert "unavailable" not in msg["content"]
    assert "How many fingers am I holding up?" in msg["content"]


async def test_non_visual_question_sends_no_image():
    with FakeOllama(Costs(image_s=0.05, prefill_s=0.02, token_s=0.002)) as fo:
        sess, sock = await session_for(fo)
        await push_frames(sess, 3)
        await ask(sess, sock, "What is two plus two?")
        msg = last_user(fo)
        await sess.close()
    assert not msg.get("images")


async def test_camera_off_is_reported_honestly():
    with FakeOllama(Costs(image_s=0.05, prefill_s=0.02, token_s=0.002)) as fo:
        sess, sock = await session_for(fo)
        await ask(sess, sock, "How many fingers am I holding up?")
        msg = last_user(fo)
        await sess.close()
    assert not msg.get("images")
    assert "no video available (camera off)" in msg["content"]


async def test_vision_llm_without_vlm_is_available_and_not_contradicted():
    with FakeOllama(Costs(image_s=0.05, prefill_s=0.02, token_s=0.002)) as fo:
        sess, sock = await session_for(fo, vlm_provider="none")
        assert sess.p.vision_available and sess.p.vision_via == "llm"
        sent = await push_frames(sess, 4)
        await ask(sess, sock, "Is my hand raised?")
        msg = last_user(fo)
        system = [b for b in fo.bodies if b.get("stream")][-1]["messages"][0]["content"]
        await sess.close()
    assert base64.b64decode(msg["images"][0]) in sent
    assert "unavailable" not in msg["content"] and "cannot see" not in system
