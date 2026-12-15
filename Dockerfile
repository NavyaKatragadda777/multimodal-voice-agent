# syntax=docker/dockerfile:1
# CPU image (default):
#   docker build -t mva:cpu .
# NVIDIA GPU image (RTX 4090 etc.): CUDA 12 + cuDNN 9, as required by CTranslate2 >= 4.5
#   docker build -t mva:gpu --build-arg BASE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 --build-arg GPU=1 .
ARG BASE=python:3.11-slim
FROM ${BASE}

ARG GPU=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 DEBIAN_FRONTEND=noninteractive

# espeak-ng: fallback TTS + benchmark speech; bzip2: model archives
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng ca-certificates bzip2 \
    && if [ "$GPU" = "1" ]; then apt-get install -y --no-install-recommends python3 python3-pip \
         python-is-python3; fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt
# GPU: ONNX Runtime with the CUDA provider for Silero/sherpa (faster-whisper uses CTranslate2's own CUDA)
RUN if [ "$GPU" = "1" ]; then python -m pip uninstall -y onnxruntime && python -m pip install onnxruntime-gpu; fi

COPY . .
# Silero VAD + Moonshine ASR + Piper voice from PyPI / official GitHub releases
RUN python scripts/download_models.py

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
