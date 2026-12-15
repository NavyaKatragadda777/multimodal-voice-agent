"""Locate and validate local model directories (one definition for loaders,
``scripts/download_models.py`` and ``scripts/doctor.py``).

Paths are resolved relative to the project's ``models/`` directory unless they are
absolute; ``~`` and ``$VARS`` are expanded. A directory that exists but lacks the
required files is reported precisely (what is missing, where we looked, and the
command that repairs it) instead of a bare path. One level of nesting is accepted
(``models/<name>/<name>/...``, as produced by extracting an archive into a folder
that already had the model's name).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

# kind -> (required patterns, each a tuple of alternatives; download key)
SPECS: dict[str, tuple[list[tuple[str, ...]], str]] = {
    "moonshine": ([("preprocess.onnx",), ("encode.int8.onnx", "encode.onnx"),
                   ("uncached_decode.int8.onnx", "uncached_decode.onnx"),
                   ("cached_decode.int8.onnx", "cached_decode.onnx"), ("tokens.txt",)], "moonshine"),
    "whisper": ([("*encoder.int8.onnx", "*encoder.onnx"), ("*decoder.int8.onnx", "*decoder.onnx"),
                 ("*tokens.txt",)], "whisper"),
    "streaming": ([("encoder*.onnx",), ("decoder*.onnx",), ("joiner*.onnx",), ("tokens.txt",)], "streaming"),
    "piper": ([("*.onnx",), ("tokens.txt",), ("espeak-ng-data",)], "piper"),
}


class ModelNotFound(FileNotFoundError):
    pass


def expand(path: str) -> str:
    return os.path.expandvars(os.path.expanduser(path))


def missing_files(d: Path, kind: str) -> list[str]:
    req, _ = SPECS[kind]
    if not d.is_dir():
        return ["/".join(a) for a in req]
    return [" or ".join(alts) for alts in req if not any(any(d.glob(p)) for p in alts)]


def resolve_model_dir(path: str, kind: str) -> Path:
    """The directory holding a complete ``kind`` model, or ModelNotFound explaining why not."""
    d = Path(expand(path))
    if not missing_files(d, kind):
        return d
    if d.is_dir():  # accept exactly one nested level
        subs = [c for c in d.iterdir() if c.is_dir() and not missing_files(c, kind)]
        if len(subs) == 1:
            return subs[0]
    key = SPECS[kind][1]
    if not d.exists():
        why = "directory does not exist"
        if d.is_symlink():
            why = f"broken symlink -> {os.readlink(d)}"
    else:
        why = "incomplete: missing " + ", ".join(missing_files(d, kind))
    raise ModelNotFound(f"{kind} model at {d}: {why}. Fix: python scripts/download_models.py "
                        f"--only {key} --force  (or point the setting at a complete model directory)")


def check(path: str, kind: str) -> Optional[str]:
    """None if usable, else the reason."""
    try:
        resolve_model_dir(path, kind)
        return None
    except ModelNotFound as exc:
        return str(exc)
