"""Shared adapter metadata."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from urllib.parse import urlparse

LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal", "ollama", "vllm")


def is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in LOCAL_HOSTS or host.startswith(("192.168.", "10.")) or host.endswith(".local")


@dataclass
class ProviderInfo:
    kind: str  # asr | llm | vlm | tts
    name: str  # e.g. faster_whisper, openai_compat, ollama, sherpa_piper, mock
    model: str = ""
    remote: bool = False  # network/API call involved
    mock: bool = False  # simulated output; latencies are NOT real model performance

    def as_dict(self) -> dict:
        return asdict(self) | {"label": self.label}

    @property
    def label(self) -> str:
        tag = "MOCK" if self.mock else ("API" if self.remote else "LOCAL")
        return f"{self.name}{':' + self.model if self.model else ''} [{tag}]"
