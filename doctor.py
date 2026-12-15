#!/usr/bin/env python
"""Environment doctor: checks the things that made earlier runs behave differently.

    python scripts/doctor.py            # human-readable report, exit 1 on failures
    python scripts/doctor.py --json     # machine-readable

Checks: interpreter and virtualenv, packages (sherpa_onnx etc.), model files,
espeak-ng, where each key setting comes from (shell environment vs .env vs
default — exported shell variables override .env), mock-fallback exposure,
the Ollama server (reachable, models pulled, models loaded / GPU share),
port 8000, and memory pressure on macOS.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS: list[dict] = []
KEYS = ["RUN_MODE", "ALLOW_MOCK", "FALLBACK_TO_MOCK", "LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL",
        "LLM_VISION", "VLM_PROVIDER", "VLM_BASE_URL", "VLM_MODEL", "VLM_CAPTION_MODE",
        "VLM_SHARED_WITH_LLM", "ASR_PROVIDER", "SHERPA_MOONSHINE_DIR", "TTS_PROVIDER",
        "PIPER_MODEL_DIR", "VAD_BACKEND", "LLM_FIRST_TOKEN_TIMEOUT_S", "FRAME_MAX_FOR_VLM"]


def add(status: str, name: str, detail: str = "") -> None:
    RESULTS.append({"status": status, "check": name, "detail": detail})


def read_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.split(" #", 1)[0].strip().strip('"').strip("'")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    # captured BEFORE config.py loads .env (load_dotenv never overrides the shell)
    shell_env = {k: os.environ[k] for k in KEYS if k in os.environ}
    dotenv = read_dotenv(ROOT / ".env")

    # --- interpreter
    v = sys.version_info
    add("ok" if v >= (3, 10) else "fail", "python version",
        f"{platform.python_version()} at {sys.executable}" + ("" if v >= (3, 10) else " (need >= 3.10)"))
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    add("ok" if in_venv else "warn", "virtualenv active",
        sys.prefix if in_venv else "not in a venv: run `source .venv/bin/activate` first")

    # --- packages
    for mod, why in (("sherpa_onnx", "Moonshine ASR + Piper TTS"), ("onnxruntime", "Silero VAD"),
                     ("numpy", "core"), ("httpx", "LLM/VLM clients"), ("uvicorn", "server"),
                     ("websockets", "WebSocket transport"), ("dotenv", ".env loading")):
        try:
            m = __import__(mod)
            add("ok", f"package {mod}", f"{getattr(m, '__version__', 'installed')} ({why})")
        except Exception as exc:
            add("fail" if mod != "dotenv" else "warn", f"package {mod}", f"{exc} - needed for {why}")

    from config import Settings
    s = Settings.from_env()

    # --- setting provenance
    prov = {}
    for k in KEYS:
        src = "shell" if k in shell_env else (".env" if k in dotenv else "default")
        prov[k] = {"value": getattr(s, k.lower(), None), "source": src}
        if k in shell_env and k in dotenv and shell_env[k] != dotenv[k]:
            add("warn", f"setting {k}", f"shell exports {shell_env[k]!r} which OVERRIDES .env {dotenv[k]!r}"
                f" (run `unset {k}` or fix your shell profile)")
    add("ok" if (ROOT / ".env").exists() else "fail", ".env file",
        str(ROOT / ".env") if (ROOT / ".env").exists() else
        f"missing at {ROOT / '.env'}: without it LLM/VLM are not configured (LLM runs as MOCK). "
        "Run: python scripts/setup_env.py")

    # --- models
    vad = Path(s.model_path("silero_vad.onnx"))
    add("ok" if vad.exists() else "fail", "Silero VAD model", str(vad))
    from speech.model_files import check as model_check
    for key, sub, kind in (("ASR (Moonshine)", s.sherpa_moonshine_dir, "moonshine"),
                           ("TTS (Piper)", s.piper_model_dir, "piper")):
        problem = model_check(s.model_path(sub), kind)
        add("ok" if not problem else "fail", f"{key} model", problem or s.model_path(sub))
    esp = shutil.which("espeak-ng")
    add("ok" if esp else "warn", "espeak-ng", esp or "not found (brew install espeak-ng); needed for the espeak "
                                                      "TTS fallback and some tests")

    # --- mock exposure
    if str(s.run_mode).lower() != "real" and s.allow_mock:
        add("warn", "mock fallback", "RUN_MODE=%s with ALLOW_MOCK=true: a missing real ASR/TTS silently becomes "
            "a MOCK provider (e.g. '[mock transcript ...]'). Use RUN_MODE=real to fail loudly instead."
            % s.run_mode)

    # --- Ollama
    import httpx
    for role, prov_name, url, model in (("LLM", s.llm_provider, s.llm_base_url, s.llm_model),
                                        ("VLM", s.vlm_provider, s.vlm_base_url, s.vlm_model)):
        if prov_name != "ollama" and "11434" not in (url or ""):
            continue
        base = (url or "").rstrip("/").removesuffix("/v1")
        try:
            tags = httpx.get(f"{base}/api/tags", timeout=3).json()
            names = [m["name"] for m in tags.get("models", [])]
            have = model in names or f"{model}:latest" in names
            add("ok" if have else "fail", f"Ollama {role} model", f"{model} at {base}" +
                ("" if have else f" NOT pulled (ollama pull {model}); available: {names}"))
            ps = httpx.get(f"{base}/api/ps", timeout=3).json().get("models", [])
            for m in ps:
                size, vram = m.get("size", 0), m.get("size_vram", 0)
                gpu = 100 * vram / size if size else 0
                add("ok" if gpu > 90 else "warn", f"Ollama loaded {m.get('name')}",
                    f"{size / 1e9:.1f} GB, {gpu:.0f}% on GPU" + ("" if gpu > 90 else
                                                               " (partly on CPU: slow; model too big for memory)"))
        except Exception as exc:
            add("fail", f"Ollama {role} server", f"{base} unreachable: {exc} (start it with `ollama serve`)")

    # --- port
    sk = socket.socket()
    try:
        sk.bind(("127.0.0.1", args.port))
        add("ok", f"port {args.port}", "free")
    except OSError:
        add("warn", f"port {args.port}", f"in use: another server instance may be running "
                                          f"(lsof -nP -iTCP:{args.port} -sTCP:LISTEN)")
    finally:
        sk.close()

    # --- memory (macOS)
    if platform.system() == "Darwin":
        try:
            mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()) / 2**30
            swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"]).decode().strip()
            add("ok" if mem >= 16 else "warn", "memory", f"{mem:.0f} GB RAM; swap: {swap}" +
                ("" if mem >= 16 else " - a 3B vision model + ASR/TTS + browser leaves little headroom; "
                                      "heavy swap stalls the server (WebSocket 1011 drops)"))
        except Exception as exc:
            add("warn", "memory", str(exc))

    report = {"environment": {"python": platform.python_version(), "executable": sys.executable,
                              "platform": platform.platform()},
              "settings": prov, "checks": RESULTS}
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        icon = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}
        for r in RESULTS:
            print(f"[{icon[r['status']]}] {r['check']}: {r['detail']}")
        print("\nkey settings (value <- source):")
        for k, d in prov.items():
            print(f"  {k} = {d['value']!r} <- {d['source']}")
    return 1 if any(r["status"] == "fail" for r in RESULTS) else 0


if __name__ == "__main__":
    sys.exit(main())
