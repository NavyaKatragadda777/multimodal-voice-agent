#!/usr/bin/env python
"""Measure a real Ollama server: the numbers that decide the hardware plan.

    python scripts/ollama_probe.py --model qwen2.5vl:3b                  # Mac, local
    python scripts/ollama_probe.py --url http://GPU-HOST:11434 --model qwen2.5vl:7b
    python scripts/ollama_probe.py --model gemma3:1b --vlm-model qwen2.5vl:3b   # split models

Every number is measured against the server you point it at (nothing simulated).
Results are printed and saved to benchmarks/results/ollama_probe_<host>_<model>.json.

Measured:
  load              first request after unloading (cold start incl. model load)
  text_ttft         time to first token, short chat prompt (warm), median of N
  decode_tok_s      generation speed
  image_ttft        time to first token with one 320x240 webcam-sized JPEG
  caption_total     a full non-streaming caption (what background captioning costs)
  text_behind_caption   text TTFT when a caption was started 0.2 s earlier
                         (contention when LLM and VLM share the server)
  text_after_cancelled_caption  same, but the caption request is cancelled first:
                         shows whether cancelling frees the server or the image
                         prefill keeps running
  parallel_text     two text chats at once: ~2x TTFT => requests are serialised
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROMPT = [{"role": "system", "content": "You are a concise voice assistant. Answer in one short sentence."},
          {"role": "user", "content": "What is a good name for a goldfish?"}]
CAPTION = "Describe this webcam image in one short sentence."


def webcam_jpeg(path: str | None) -> str:
    if path:
        return base64.b64encode(Path(path).read_bytes()).decode()
    from benchmarks.fixtures import scene_image  # synthetic 320x240 JPEG, like the browser sends
    return base64.b64encode(scene_image(2, 0.0)).decode()


async def stream_chat(c: httpx.AsyncClient, url: str, model: str, messages: list, num_predict: int = 40,
                      cancel_after: float | None = None) -> dict:
    body = {"model": model, "messages": messages, "stream": True, "keep_alive": "30m",
            "options": {"num_predict": num_predict, "temperature": 0.2}}
    t0 = time.perf_counter()
    first, n = None, 0
    try:
        async with c.stream("POST", f"{url}/api/chat", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if d.get("message", {}).get("content"):
                    n += 1
                    if first is None:
                        first = time.perf_counter() - t0
                if d.get("done"):
                    break
    except asyncio.CancelledError:
        return {"cancelled_after_s": round(time.perf_counter() - t0, 3)}
    total = time.perf_counter() - t0
    return {"ttft_s": None if first is None else round(first, 3), "total_s": round(total, 3), "tokens": n,
            "tok_s": round((n - 1) / (total - first), 1) if first and n > 1 and total > first else None}


async def caption(c: httpx.AsyncClient, url: str, model: str, img: str) -> dict:
    t0 = time.perf_counter()
    r = await c.post(f"{url}/api/chat", json={
        "model": model, "stream": False, "keep_alive": "30m", "options": {"num_predict": 40},
        "messages": [{"role": "user", "content": CAPTION, "images": [img]}]})
    r.raise_for_status()
    return {"total_s": round(time.perf_counter() - t0, 3),
            "text": r.json().get("message", {}).get("content", "")[:120]}


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


async def run(a) -> dict:
    url = a.url.rstrip("/").removesuffix("/v1")
    vlm = a.vlm_model or a.model
    img = webcam_jpeg(a.image)
    out: dict = {"url": url, "llm_model": a.model, "vlm_model": vlm, "repeats": a.repeats,
                 "client": {"platform": platform.platform(), "machine": platform.machine()},
                 "measured": True}
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=5)) as c:
        out["server_version"] = (await c.get(f"{url}/api/version")).json().get("version")
        if a.cold:
            for m in {a.model, vlm}:  # unload, then time the first request
                await c.post(f"{url}/api/generate", json={"model": m, "keep_alive": 0})
            await asyncio.sleep(1.0)
            out["load"] = await stream_chat(c, url, a.model, PROMPT, 8)
        else:
            await stream_chat(c, url, a.model, PROMPT, 4)  # warm
        out["loaded_models"] = [{"name": m.get("name"), "size_gb": round(m.get("size", 0) / 1e9, 2),
                                 "gpu_pct": round(100 * m.get("size_vram", 0) / max(1, m.get("size", 1)))}
                                for m in (await c.get(f"{url}/api/ps")).json().get("models", [])]
        texts = [await stream_chat(c, url, a.model, PROMPT) for _ in range(a.repeats)]
        out["text_ttft_s"] = med([t["ttft_s"] for t in texts])
        out["decode_tok_s"] = med([t["tok_s"] for t in texts])
        img_msgs = [{"role": "user", "content": "What do you see? One sentence.", "images": [img]}]
        await caption(c, url, vlm, img)  # warm the VLM / image path
        out["image_ttft_s"] = med([(await stream_chat(c, url, vlm, img_msgs))["ttft_s"]
                                   for _ in range(a.repeats)])
        caps = [await caption(c, url, vlm, img) for _ in range(a.repeats)]
        out["caption_total_s"] = med([x["total_s"] for x in caps])
        out["caption_example"] = caps[-1]["text"]

        behind, after_cancel, par = [], [], []
        for _ in range(a.repeats):
            cap = asyncio.create_task(caption(c, url, vlm, img))
            await asyncio.sleep(0.2)
            behind.append((await stream_chat(c, url, a.model, PROMPT))["ttft_s"])
            await cap
            cap = asyncio.create_task(caption(c, url, vlm, img))
            await asyncio.sleep(0.2)
            cap.cancel()
            try:
                await cap
            except (asyncio.CancelledError, Exception):
                pass
            after_cancel.append((await stream_chat(c, url, a.model, PROMPT))["ttft_s"])
            r1, r2 = await asyncio.gather(stream_chat(c, url, a.model, PROMPT),
                                          stream_chat(c, url, a.model, PROMPT))
            par.append(max(r1["ttft_s"] or 0, r2["ttft_s"] or 0))
        out["text_ttft_behind_caption_s"] = med(behind)
        out["text_ttft_after_cancelled_caption_s"] = med(after_cancel)
        out["parallel_text_slowest_ttft_s"] = med(par)
    t, b, ac, p = (out["text_ttft_s"], out["text_ttft_behind_caption_s"],
                   out["text_ttft_after_cancelled_caption_s"], out["parallel_text_slowest_ttft_s"])
    out["interpretation"] = {
        "caption_delays_text_by_s": round(b - t, 3) if b and t else None,
        "cancel_frees_server": (ac - t) < 0.5 * max(1e-6, (b - t)) if ac and b and t else None,
        "requests_serialised": (p > 1.6 * t) if p and t else None,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--model", required=True, help="LLM model, e.g. qwen2.5vl:3b")
    ap.add_argument("--vlm-model", help="VLM model if different from --model")
    ap.add_argument("--image", help="a JPEG to caption (default: synthetic 320x240 frame)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cold", action="store_true", help="unload models first and time a cold start")
    ap.add_argument("--out", help="output JSON path")
    a = ap.parse_args()
    res = asyncio.run(run(a))
    host = urlparse(res["url"]).hostname or "host"
    path = Path(a.out) if a.out else ROOT / "benchmarks" / "results" / \
        f"ollama_probe_{host}_{a.model.replace(':', '-').replace('/', '-')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
