"""Download local models from their official sources (no Hugging Face needed).

* Silero VAD (MIT)             - extracted from the ``silero-vad`` wheel on PyPI
* sherpa-onnx ASR/TTS models   - official k2-fsa GitHub release assets
    moonshine  : Moonshine-tiny English, int8 (default ASR on CPU)
    whisper    : Whisper tiny.en (ONNX)
    streaming  : streaming Zipformer transducer, 20M (true streaming ASR)
    piper      : Piper VITS voice en_US-amy-low (default neural TTS)

faster-whisper weights are fetched by faster-whisper itself from Hugging Face
on first use (ASR_MODEL=base.en / small.en / distil-large-v3 ...).

    python scripts/download_models.py                    # vad + moonshine + piper
    python scripts/download_models.py --all              # everything above
    python scripts/download_models.py --only vad streaming
    python scripts/download_models.py --verify           # check, download nothing
    python scripts/download_models.py --only piper --force   # repair an incomplete model

A model directory counts as installed only if it contains every required file
(an interrupted extraction or an empty folder used to be reported as "ok" forever).
Archives are extracted into a temporary directory and moved into place only when
complete.
"""
from __future__ import annotations

import argparse
import glob
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from speech.model_files import missing_files  # noqa: E402

MODELS = ROOT / "models"
GH = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
ASSETS = {
    "moonshine": ("asr-models", "sherpa-onnx-moonshine-tiny-en-int8"),
    "whisper": ("asr-models", "sherpa-onnx-whisper-tiny.en"),
    "streaming": ("asr-models", "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"),
    "piper": ("tts-models", "vits-piper-en_US-amy-low"),
}
DEFAULT = ["vad", "moonshine", "piper"]


def silero(force: bool = False, verify: bool = False) -> bool:
    dest = MODELS / "silero_vad.onnx"
    if dest.exists() and dest.stat().st_size < 100_000:
        print(f"bad   {dest.name}: only {dest.stat().st_size} bytes")
        if verify:
            return False
        force = True
    if verify:
        print(f"{'ok   ' if dest.exists() else 'MISSING'} {dest}")
        return dest.exists()
    if dest.exists() and not force:
        print(f"ok    {dest.name}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", "silero-vad", "--no-deps", "-q",
                        "-d", tmp], check=True)
        with zipfile.ZipFile(glob.glob(f"{tmp}/silero_vad-*.whl")[0]) as z:
            dest.write_bytes(z.read("silero_vad/data/silero_vad.onnx"))
    print(f"wrote {dest.name}")
    return True


def sherpa(key: str, force: bool = False, verify: bool = False, archive: Path | None = None) -> bool:
    tag, name = ASSETS[key]
    dest = MODELS / name
    missing = missing_files(dest, key)
    if not missing:
        print(f"ok    {dest}")
        return True
    state = "MISSING" if not dest.exists() else "INCOMPLETE (missing " + ", ".join(missing) + ")"
    print(f"{state:8} {dest}")
    if verify:
        return False
    if dest.exists() or dest.is_symlink():
        if not force:
            print(f"      re-run with --force to replace it (it will be moved to {name}.broken)")
            return False
        broken = MODELS / f"{name}.broken"
        shutil.rmtree(broken, ignore_errors=True)
        dest.rename(broken)
    with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
        arc = archive
        if arc is None:
            url = f"{GH}/{tag}/{name}.tar.bz2"
            print(f"get   {url}")
            arc = Path(tmp) / f"{name}.tar.bz2"
            urllib.request.urlretrieve(url, arc)
        stage = Path(tmp) / "x"
        with tarfile.open(arc) as t:
            try:
                t.extractall(stage, filter="data")  # safe extraction (Python ≥ 3.12 / backports)
            except TypeError:  # pragma: no cover - older Python
                for m in t.getmembers():
                    if m.name.startswith(("/", "..")) or ".." in Path(m.name).parts:
                        raise RuntimeError(f"unsafe path in archive: {m.name}")
                t.extractall(stage)
        src = stage / name if (stage / name).is_dir() else stage
        still = missing_files(src, key)
        if still:
            raise RuntimeError(f"archive for {name} is incomplete: missing {', '.join(still)}")
        src.rename(dest)  # same filesystem: atomic
    print(f"wrote {dest}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", choices=["vad", *ASSETS])
    ap.add_argument("--force", action="store_true", help="replace incomplete model directories")
    ap.add_argument("--verify", action="store_true", help="only check; exit 1 if anything is missing")
    ap.add_argument("--archive", type=Path, help="use a downloaded .tar.bz2 instead (with one --only)")
    a = ap.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    wanted = a.only or (["vad", *ASSETS] if a.all else DEFAULT)
    ok = True
    for k in wanted:
        if k == "vad":
            ok &= silero(a.force, a.verify)
        else:
            ok &= sherpa(k, a.force, a.verify, a.archive if len(wanted) == 1 else None)
    print(f"models directory: {MODELS}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
