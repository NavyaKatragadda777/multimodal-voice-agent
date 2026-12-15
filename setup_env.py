#!/usr/bin/env python
"""Write a verified .env for a local (or GPU-server) Ollama setup.

    python scripts/setup_env.py                                # Ollama at localhost, model qwen2.5vl:3b
    python scripts/setup_env.py --model qwen2.5vl:3b --url http://localhost:11434
    python scripts/setup_env.py --url http://GPU-HOST:11434 --model qwen2.5:7b-instruct --vlm-model qwen2.5vl:7b
    python scripts/setup_env.py --model gemma3:1b --vision-model qwen2.5vl:3b   # fast text + vision for camera questions

Nothing is assumed: the script checks that Ollama answers, that each model is
pulled, which capabilities Ollama reports for it (vision or not), and that the
local ASR/TTS/VAD model files are complete. It then writes .env (an existing
.env is kept as .env.bak) with RUN_MODE=real, so a missing provider stops the
server at startup instead of silently becoming a mock.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from speech.model_files import check  # noqa: E402


def ollama_model(url: str, model: str) -> list[str]:
    """Capabilities of a pulled model; raises SystemExit with the fix otherwise."""
    try:
        tags = httpx.get(f"{url}/api/tags", timeout=5).json()
    except Exception as exc:
        raise SystemExit(f"Ollama is not reachable at {url} ({type(exc).__name__}). Start it: ollama serve")
    names = {m.get("name", "") for m in tags.get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        raise SystemExit(f"model {model!r} is not pulled at {url}. Run: ollama pull {model}\n"
                         f"available: {sorted(names)}")
    r = httpx.post(f"{url}/api/show", json={"model": model}, timeout=10)
    caps = r.json().get("capabilities") if r.status_code == 200 else None
    return list(caps) if caps is not None else []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--model", default="qwen2.5vl:3b", help="LLM model")
    ap.add_argument("--vlm-model", help="separate vision model (default: the LLM, if it can see)")
    ap.add_argument("--vision-model", help="route camera questions to this vision model (VISION_LLM_MODEL); "
                                          "ordinary turns stay on --model")
    ap.add_argument("--out", default=str(ROOT / ".env"))
    ap.add_argument("--models-dir", default=str(ROOT / "models"),
                    help="where the local ASR/TTS/VAD models are (default: <project>/models)")
    ap.add_argument("--allow-missing-local-models", action="store_true",
                    help="write .env even if ASR/TTS model files are missing (RUN_MODE=auto)")
    a = ap.parse_args()
    url = a.url.rstrip("/").removesuffix("/v1")

    caps = ollama_model(url, a.model)
    llm_vision = "vision" in caps
    route = None
    if a.vision_model:
        vcaps = ollama_model(url, a.vision_model)
        if vcaps and "vision" not in vcaps:
            raise SystemExit(f"{a.vision_model!r} has no vision capability (Ollama reports {vcaps})")
        route = a.vision_model
        print(f"ok   camera questions -> {route} (capabilities={vcaps or 'not reported'})")
    vlm = a.vlm_model or (a.model if llm_vision and not route else None)
    vlm_caps = ollama_model(url, vlm) if vlm and vlm != a.model else caps
    if vlm and caps is not None and vlm_caps and "vision" not in vlm_caps:
        raise SystemExit(f"{vlm!r} has no vision capability (Ollama reports {vlm_caps})")
    print(f"ok   Ollama {url}: {a.model} capabilities={caps or 'not reported'}")
    if vlm:
        print(f"ok   vision model: {vlm}")
    elif route:
        pass
    else:
        print("WARN no vision model: camera questions will be answered with 'I cannot see'")

    models = Path(a.models_dir).expanduser().resolve()
    local = {"ASR (Moonshine)": check(str(models / "sherpa-onnx-moonshine-tiny-en-int8"), "moonshine"),
             "TTS (Piper)": check(str(models / "vits-piper-en_US-amy-low"), "piper")}
    vad_ok = (models / "silero_vad.onnx").is_file()
    bad = {k: v for k, v in local.items() if v}
    for k, v in local.items():
        print(("ok   " if not v else "FAIL ") + k + ("" if not v else f": {v}"))
    print(("ok   " if vad_ok else "FAIL ") + "Silero VAD" + ("" if vad_ok else f": {models / 'silero_vad.onnx'} missing"))
    if (bad or not vad_ok) and not a.allow_missing_local_models:
        print("\nFix first:  python scripts/download_models.py --force   (then re-run this script)")
        return 1

    lines = [
        "# written by scripts/setup_env.py (verified against the running Ollama)",
        "RUN_MODE=" + ("real" if not bad and vad_ok else "auto"),
        "ALLOW_MOCK=false",
        "FALLBACK_TO_MOCK=false",
        "LLM_PROVIDER=ollama", f"LLM_BASE_URL={url}", f"LLM_MODEL={a.model}",
        f"LLM_VISION={'true' if llm_vision else 'false'}",
        "LLM_MAX_TOKENS=80",
    ]
    if route:
        lines += [f"VISION_LLM_MODEL={route}"]
    if vlm:
        lines += ["VLM_PROVIDER=ollama", f"VLM_BASE_URL={url}", f"VLM_MODEL={vlm}", "FRAME_MAX_FOR_VLM=1"]
    else:
        lines += ["VLM_PROVIDER=none"]
    lines += ["ASR_PROVIDER=sherpa_moonshine", "SHERPA_MOONSHINE_DIR=sherpa-onnx-moonshine-tiny-en-int8",
              "TTS_PROVIDER=piper", "PIPER_MODEL_DIR=vits-piper-en_US-amy-low", "VAD_BACKEND=silero"]
    if models != (ROOT / "models").resolve():
        lines.append(f"MODELS_DIR={models}")
    out = Path(a.out)
    if out.exists():
        shutil.copy2(out, out.with_suffix(".bak"))
        print(f"kept the previous file as {out.with_suffix('.bak')}")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
