#!/usr/bin/env python
"""Compare Ollama models for the voice agent with the app's real prompts.

    python scripts/compare_models.py --models gemma3:1b qwen2.5vl:3b
    python scripts/compare_models.py --models gemma3:1b qwen2.5vl:3b --num-ctx 2048
    python scripts/compare_models.py --models qwen2.5vl:3b --image hand.jpg --question \\
        "How many fingers am I holding up?" --expect "two|2"

For each model, measured against the running Ollama (nothing simulated):
* cold_prompt_ttft_ms  first token for a prompt Ollama has not cached (random prefix):
                       what an un-primed first turn costs; on a model partly on the
                       CPU this is where hundreds of ms go
* turn_ttft_ms         first token per turn of a scripted multi-turn conversation built
                       with the app's own ConversationManager (system prompt + history)
* first_phrase_ms      time until the first 3 words exist (TTS can start then)
* decode_tok_s         generation speed
* checks               simple answer checks (facts, arithmetic, context from earlier turns)
* image check          optional: one photo + question + expected regex

Results are printed and saved to benchmarks/results/compare_models_<host>.json.
Answer checks are keyword matches: a guide, not a quality benchmark.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import platform
import random
import re
import statistics
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import Settings  # noqa: E402
from inference.conversation import ConversationManager  # noqa: E402
from inference.llm_client import to_ollama_messages  # noqa: E402

# (user turn, regex the answer should match, or None for a turn that only sets context)
SCRIPT = [
    ("Hello.", None),
    ("What is the capital of France?", r"paris"),
    ("My name is Navya and I have a red car.", None),
    ("What is seven plus five?", r"\b(12|twelve)\b"),
    ("What is my name?", r"navya"),
    ("What colour is my car?", r"\bred\b"),
]


async def chat(c, url, model, messages, opts, max_tokens=60) -> dict:
    body = {"model": model, "messages": messages, "stream": True, "keep_alive": "30m",
            "options": {**opts, "num_predict": max_tokens, "temperature": 0.2}}
    t0 = time.perf_counter()
    first = phrase = None
    text, n = "", 0
    async with c.stream("POST", f"{url}/api/chat", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line:
                continue
            d = json.loads(line)
            piece = (d.get("message") or {}).get("content") or ""
            if piece:
                n += 1
                text += piece
                now = time.perf_counter()
                first = first or now - t0
                if phrase is None and len(text.split()) >= 3:
                    phrase = now - t0
            if d.get("done"):
                break
    total = time.perf_counter() - t0
    return {"ttft_ms": None if first is None else round(first * 1000, 1),
            "first_phrase_ms": None if phrase is None else round(phrase * 1000, 1),
            "tok_s": round((n - 1) / (total - first), 1) if first and n > 1 and total > first else None,
            "text": text.strip()}


async def run_model(c, url, model, opts, s: Settings, image: str | None, question: str, expect: str | None):
    out: dict = {"model": model}
    sys_msg = {"role": "system", "content": s.system_prompt}
    await chat(c, url, model, [sys_msg, {"role": "user", "content": 'User said: "Hi."'}], opts, 2)  # load + prime
    ps = (await c.get(f"{url}/api/ps")).json().get("models", [])
    me = next((m for m in ps if m.get("name") == model), None)
    if me:
        out["loaded"] = {"size_gb": round(me.get("size", 0) / 1e9, 2),
                         "gpu_pct": round(100 * me.get("size_vram", 0) / max(1, me.get("size", 1)))}
    colds = []
    for _ in range(3):  # a prefix Ollama cannot have cached
        nonce = {"role": "system", "content": f"[session {random.getrandbits(48):x}] " + s.system_prompt}
        colds.append((await chat(c, url, model, [nonce, {"role": "user", "content": 'User said: "Hello."'}],
                                 opts, 8))["ttft_ms"])
    out["cold_prompt_ttft_ms"] = statistics.median([x for x in colds if x is not None])
    conv = ConversationManager(s.system_prompt, s.max_history_turns)
    turns, passed, total = [], 0, 0
    for i, (q, rx) in enumerate(SCRIPT):
        msgs = to_ollama_messages(conv.build_messages(q))
        r = await chat(c, url, model, msgs, opts)
        conv.add_user(q, i + 1)
        conv.add_assistant(r["text"], i + 1)
        ok = None if rx is None else bool(re.search(rx, r["text"], re.I))
        if ok is not None:
            total += 1
            passed += ok
        turns.append({"user": q, "answer": r["text"][:160], "check": ok, **{k: r[k] for k in
                                                                         ("ttft_ms", "first_phrase_ms", "tok_s")}})
    out["turns"] = turns
    out["checks_passed"] = f"{passed}/{total}"
    later = [t["ttft_ms"] for t in turns[1:] if t["ttft_ms"] is not None]
    out["turn_ttft_ms_median"] = statistics.median(later) if later else None
    fp = [t["first_phrase_ms"] for t in turns[1:] if t["first_phrase_ms"] is not None]
    out["first_phrase_ms_median"] = statistics.median(fp) if fp else None
    out["decode_tok_s_median"] = statistics.median([t["tok_s"] for t in turns if t["tok_s"]] or [0])
    if image:
        b64 = base64.b64encode(Path(image).read_bytes()).decode()
        msgs = [sys_msg, {"role": "user", "content": f'Visual context: 1 frame from the user\'s webcam is '
                          f'attached; answer only from what it shows.\nUser said: "{question}"', "images": [b64]}]
        r = await chat(c, url, model, msgs, opts)
        out["image"] = {"question": question, "answer": r["text"][:200], "ttft_ms": r["ttft_ms"],
                        "check": None if not expect else bool(re.search(expect, r["text"], re.I))}
    return out


async def main_async(a) -> dict:
    url = a.url.rstrip("/").removesuffix("/v1")
    s = Settings.from_env()
    opts = {}
    if a.num_ctx:
        opts["num_ctx"] = a.num_ctx
    if a.num_gpu is not None:
        opts["num_gpu"] = a.num_gpu
    res = {"url": url, "options": opts, "measured": True,
           "client": {"platform": platform.platform(), "machine": platform.machine()}, "models": []}
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=5)) as c:
        res["server_version"] = (await c.get(f"{url}/api/version")).json().get("version")
        for m in a.models:
            print(f"... {m}", file=sys.stderr)
            res["models"].append(await run_model(c, url, m, opts, s, a.image, a.question, a.expect))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--num-ctx", type=int, default=0)
    ap.add_argument("--num-gpu", type=int)
    ap.add_argument("--image")
    ap.add_argument("--question", default="How many fingers am I holding up?")
    ap.add_argument("--expect", help="regex the image answer must match, e.g. 'two|2'")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.image and not Path(a.image).is_file():
        ap.error(f"image not found: {Path(a.image).resolve()} (take a photo first, e.g. "
                 "ffmpeg -f avfoundation -video_size 1280x720 -framerate 30 -i 0 -frames:v 1 hand.jpg)")
    res = asyncio.run(main_async(a))
    host = urlparse(res["url"]).hostname or "host"
    path = Path(a.out) if a.out else ROOT / "benchmarks" / "results" / f"compare_models_{host}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    print(f"{'model':16} {'gpu%':>5} {'cold':>7} {'turn':>7} {'phrase':>7} {'tok/s':>6}  checks")
    for m in res["models"]:
        print(f"{m['model']:16} {str(m.get('loaded', {}).get('gpu_pct', '?')):>5} {m['cold_prompt_ttft_ms']:>7} "
              f"{m['turn_ttft_ms_median']!s:>7} {m['first_phrase_ms_median']!s:>7} {m['decode_tok_s_median']:>6}  "
              f"{m['checks_passed']}" + (f"  image: {m['image']['check']}" if "image" in m else ""))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
