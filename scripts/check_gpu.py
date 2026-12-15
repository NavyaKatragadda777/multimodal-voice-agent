"""GPU / CUDA compatibility check. Prints what each inference backend can use,
and the recommended settings. It never installs anything.

    python scripts/check_gpu.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as exc:
        return f"error: {exc}"


def main() -> None:
    r: dict = {"python": sys.version.split()[0]}
    if shutil.which("nvidia-smi"):
        r["nvidia_smi"] = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                               "--format=csv,noheader"])
        r["cuda_driver_version"] = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    else:
        r["nvidia_smi"] = "not found (no NVIDIA driver visible)"
    try:
        import torch
        r["torch"] = {"version": torch.__version__, "cuda_build": torch.version.cuda,
                      "cuda_available": torch.cuda.is_available(),
                      "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except ImportError:
        r["torch"] = "not installed (not required: no component depends on PyTorch)"
    try:
        import ctranslate2
        n = ctranslate2.get_cuda_device_count()
        r["ctranslate2"] = {"version": ctranslate2.__version__, "cuda_devices": n,
                            "cpu_compute_types": sorted(ctranslate2.get_supported_compute_types("cpu")),
                            "cuda_compute_types": sorted(ctranslate2.get_supported_compute_types("cuda")) if n else []}
    except ImportError:
        r["ctranslate2"] = "not installed (faster-whisper unavailable)"
    try:
        import onnxruntime as ort
        r["onnxruntime"] = {"version": ort.__version__, "providers": ort.get_available_providers()}
    except ImportError:
        r["onnxruntime"] = "not installed"
    try:
        import sherpa_onnx
        r["sherpa_onnx"] = sherpa_onnx.__version__
    except ImportError:
        r["sherpa_onnx"] = "not installed"
    from config import resolve_device, settings
    from speech.asr import whisper_compute_type
    dev = resolve_device(settings.device)
    r["resolved_device"] = dev
    r["faster_whisper_compute_type"] = whisper_compute_type(dev, settings.asr_compute_type)
    rec = []
    if dev == "cuda":
        rec.append("ASR_PROVIDER=faster_whisper (float16 on CUDA); e.g. ASR_MODEL=small.en or distil-large-v3")
        rec.append("Run the LLM/VLM in Ollama or vLLM on the same GPU (an RTX 4090 has 24 GB VRAM: "
                   "an 8B LLM at q4 plus a 3-7B VLM fits; keep_alive avoids reloads)")
        if "CUDAExecutionProvider" not in str(r.get("onnxruntime")):
            rec.append("Optional: pip install onnxruntime-gpu (Silero VAD is already ~0.1 ms/window on CPU)")
    else:
        rec.append("CPU only: ASR_PROVIDER=sherpa_moonshine (fastest accurate CPU option measured), "
                   "TTS_PROVIDER=piper; use a hosted or remote LLM/VLM")
    rec.append("cuDNN: CTranslate2 >= 4.5 needs CUDA 12 + cuDNN 9 (base image nvidia/cuda:12.x-cudnn-runtime)")
    r["recommendations"] = rec
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
