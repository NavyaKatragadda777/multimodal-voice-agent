"""Text/vision model routing and Ollama request options (mock-provider integration:
real session + fake Ollama; no real model runs here).

Measured on the M1 (scripts/ollama_probe.py): with one shared qwen2.5vl:3b, a caption
delayed text by ~489 ms and in-app first tokens were ~781 ms. These tests cover the
options added to reduce that: a separate text model, a primed system prompt, and
identical load options so the model is never reloaded between requests.
"""
from __future__ import annotations

import asyncio
import json

from benchmarks.fixtures import scene_image
from inference.providers import build_providers
from session import Session
from tests.conftest import FakeSocket, mock_settings
from tests.fake_ollama import Costs, FakeOllama

TEXT, VISION = "gemma3:1b", "qwen2.5vl:3b"


def routed(fo, **over):
    base = dict(llm_provider="ollama", llm_base_url=fo.url, llm_model=TEXT, llm_vision=False,
                vision_llm_model=VISION, vlm_provider="none", health_interval_s=0,
                llm_num_ctx=2048, llm_num_gpu=99)
    base.update(over)
    return mock_settings(**base)


def fake():
    return FakeOllama(Costs(image_s=0.05, prefill_s=0.02, token_s=0.002), models=(TEXT, VISION),
                      caps_by_model={TEXT: ("completion",), VISION: ("completion", "vision")})


async def run_turns(fo, s, questions, frames=True):
    p = await build_providers(s, warmup=True)
    sock = FakeSocket()
    sess = Session(s, p, sock.send_text, sock.send_bytes)
    await sess.start()
    if frames:
        for i in range(4):
            sess.video.push(scene_image(i % 3, 0, seed=i))
            await asyncio.sleep(0.12)
    metrics = []
    for q in questions:
        n = len(sock.of("turn_end"))
        await sess.handle_text(json.dumps({"type": "text", "text": q}))
        metrics.append((await sock.wait_for("turn_end", timeout=15, n=n + 1))["metrics"])
    await sess.close()
    return p, metrics


async def test_text_turns_use_text_model_and_visual_turns_the_vision_model():
    with fake() as fo:
        p, (m_text, m_vis, m_text2) = await run_turns(
            fo, routed(fo), ["Tell me a fun fact.", "How many fingers am I holding up?", "And another one?"])
        chats = [b for b in fo.bodies if b.get("stream")]
    assert p.vision_via == "vision_llm" and p.vision_available
    assert [b["model"] for b in chats] == [TEXT, VISION, TEXT]
    assert not chats[0]["messages"][-1].get("images") and len(chats[1]["messages"][-1]["images"]) == 1
    assert m_vis["images_to_llm"] and VISION in m_vis["providers"]["llm"]
    assert TEXT in m_text["providers"]["llm"] and not m_text["images_to_llm"]
    # the follow-up after a visual turn still has the full conversation (context retention)
    hist = [m["content"] for m in chats[2]["messages"]]
    assert any("fun fact" in str(c) for c in hist) and any("fingers" in str(c) for c in hist)


async def test_same_load_options_on_every_request_and_system_prompt_primed():
    with fake() as fo:
        s = routed(fo)
        await run_turns(fo, s, ["Hello.", "What am I holding?"])
        bodies = [b for b in fo.bodies if b.get("messages")]
    for b in bodies:  # chat turns and warm-up primes, both models
        assert b["options"]["num_ctx"] == 2048 and b["options"]["num_gpu"] == 99, b
    primes = [b for b in bodies if not b.get("stream") and b["options"].get("num_predict") == 1]
    assert {b["model"] for b in primes} == {TEXT, VISION}
    for b in primes:
        assert b["messages"][0] == {"role": "system", "content": s.system_prompt}
    turn = [b for b in bodies if b.get("stream")][0]
    assert turn["messages"][0]["content"] == s.system_prompt  # same prefix -> Ollama cache hit


async def test_vision_model_without_vision_capability_is_not_used():
    with FakeOllama(models=(TEXT, VISION), caps_by_model={TEXT: ("completion",), VISION: ("completion",)}) as fo:
        p = await build_providers(routed(fo), warmup=True)
    assert p.vision_llm is None and not p.vision_available
    assert any("VISION_LLM" in n and "no vision capability" in n for n in p.notes)


async def test_default_options_unchanged_when_not_configured():
    with fake() as fo:
        await run_turns(fo, routed(fo, llm_num_ctx=0, llm_num_gpu=-1, vision_llm_model=""), ["Hi."],
                        frames=False)
        turn = [b for b in fo.bodies if b.get("stream")][0]
    assert "num_ctx" not in turn["options"] and "num_gpu" not in turn["options"]
