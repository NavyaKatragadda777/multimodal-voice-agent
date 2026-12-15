"""Reproducible test inputs: real synthetic speech (espeak-ng), silence/noise,
and synthetic webcam-like JPEG sequences with known scene boundaries."""
from __future__ import annotations

import io
import shutil
import subprocess
import wave
from functools import lru_cache
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n = int(round(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


@lru_cache(maxsize=32)
def _espeak(text: str) -> Optional[bytes]:
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        return None
    return subprocess.run([exe, "--stdout", "-v", "en-us", "-s", "165", text],
                          capture_output=True, check=True, timeout=20).stdout


def synth_speech(text: str, sr: int = 16000) -> Optional[np.ndarray]:
    """Real speech audio produced by espeak-ng (None if not installed)."""
    raw = _espeak(text)
    if raw is None:
        return None
    with wave.open(io.BytesIO(raw)) as w:
        sr_in = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    return resample(data, sr_in, sr)


def silence(seconds: float, sr: int = 16000, noise_db: float = -60.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * sr)) * 10 ** (noise_db / 20)).astype(np.float32)


def to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def chunks(x: np.ndarray, ms: int = 20, sr: int = 16000):
    n = int(sr * ms / 1000)
    for i in range(0, len(x), n):
        yield x[i:i + n]


def _jpeg(img: Image.Image, q: int = 80) -> bytes:
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    return b.getvalue()


def scene_image(scene: int, t: float, w: int = 320, h: int = 240, noise: float = 4.0,
                seed: int = 0, move: bool = False) -> bytes:
    """A frame of synthetic 'scene' number ``scene`` at time t (sensor noise added)."""
    rng = np.random.default_rng(seed)
    palette = [(40, 60, 140), (150, 40, 40), (40, 130, 60), (200, 180, 60), (90, 40, 120), (20, 20, 20)]
    bg = palette[scene % len(palette)]
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    x = 60 + (int(80 * t) % 160 if move else 0)
    d.ellipse([x, 60, x + 90, 170], fill=(225, 180, 150))  # "face"
    d.rectangle([20 + scene * 30 % 200, 190, 120 + scene * 30 % 200, 230], fill=(240, 240, 240))
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, noise, (h, w, 3))
    return _jpeg(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))


def object_image(state: int, seed: int, w: int = 320, h: int = 240, noise: float = 4.0) -> bytes:
    """Static scene; ``state`` 1 = a small object (~2 % of the frame) is held up,
    2 = the object changed colour, 0 = no object."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (w, h), (40, 60, 140))
    d = ImageDraw.Draw(img)
    d.ellipse([60, 60, 150, 170], fill=(225, 180, 150))
    d.rectangle([20, 190, 120, 230], fill=(240, 240, 240))
    if state:
        d.rectangle([220, 90, 262, 132], fill=(250, 220, 30) if state == 1 else (30, 200, 60))
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, noise, (h, w, 3))
    return _jpeg(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))


def _base_room(w: int = 320, h: int = 240) -> Image.Image:
    img = Image.new("RGB", (w, h), (40, 60, 140))
    d = ImageDraw.Draw(img)
    d.ellipse([60, 60, 150, 170], fill=(225, 180, 150))
    d.rectangle([20, 190, 120, 230], fill=(240, 240, 240))
    d.rectangle([200, 30, 300, 110], fill=(120, 90, 60))
    return img


def _noisy(img: Image.Image, seed: int, gain: float = 1.0, noise: float = 4.0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = np.asarray(img, dtype=np.float32) * gain + rng.normal(0, noise, (img.height, img.width, 3))
    return _jpeg(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))


_PANORAMA: dict[int, Image.Image] = {}


def panorama(w: int = 1280, h: int = 240, seed: int = 3) -> Image.Image:
    """A wide textured 'room' for camera-pan sequences."""
    if seed not in _PANORAMA:
        rng = np.random.default_rng(seed)
        img = Image.new("RGB", (w, h), (70, 80, 90))
        d = ImageDraw.Draw(img)
        for _ in range(60):
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            s = int(rng.integers(15, 60))
            c = tuple(int(v) for v in rng.integers(30, 250, 3))
            (d.ellipse if rng.random() < 0.5 else d.rectangle)([x, y, x + s, y + s], fill=c)
        _PANORAMA[seed] = img
    return _PANORAMA[seed]


def video_sequence(kind: str, seconds: float = 10.0, fps: int = 15, seed: int = 0) -> list[tuple[float, bytes, int]]:
    """Return [(t, jpeg, scene_id)].

    kinds: static | moving | scene_cuts (a new scene every 2 s) |
           object_appears (small object appears at 1/3, changes colour at 2/3; ids 0,1,2) |
           corner_object (24 px object appears in the top-left corner at 1/3) |
           lighting (brightness dims at 1/3 and brightens at 2/3; content unchanged: id 0) |
           lighting_object (lighting step and a small object appear together at 1/2) |
           camera_pan (camera pans across a wide scene; id = quarter-frames of new content) |
           repeated (byte-identical frames; one content change at 1/2)
    The id is the *semantic* ground truth: a new id = new visual information.
    """
    frames = []
    base = _base_room()
    for i in range(int(seconds * fps)):
        t = i / fps
        if kind == "corner_object":
            img = base.copy()
            st = int(t >= seconds / 3)
            if st:
                ImageDraw.Draw(img).rectangle([6, 6, 30, 30], fill=(250, 40, 40))
            frames.append((t, _noisy(img, seed + i), st))
            continue
        if kind == "lighting":
            gain = 1.0 if t < seconds / 3 else (0.55 if t < 2 * seconds / 3 else 1.25)
            frames.append((t, _noisy(base, seed + i, gain), 0))
            continue
        if kind == "lighting_object":
            st = int(t >= seconds / 2)
            img = base.copy()
            if st:
                ImageDraw.Draw(img).rectangle([240, 150, 270, 180], fill=(250, 220, 30))
            frames.append((t, _noisy(img, seed + i, 0.6 if st else 1.0), st))
            continue
        if kind == "camera_pan":
            pan = panorama()
            x = int(min(pan.width - 320, 64 * t))  # 64 px/s
            frames.append((t, _noisy(pan.crop((x, 0, x + 320, 240)), seed + i), x // 80))
            continue
        if kind == "repeated":
            st = int(t >= seconds / 2)
            img = base.copy()
            if st:
                ImageDraw.Draw(img).ellipse([230, 140, 290, 200], fill=(30, 200, 60))
            frames.append((t, _noisy(img, 1000 + st, noise=0), st))  # identical bytes per state
            continue
        if kind == "object_appears":
            state = 0 if t < seconds / 3 else (1 if t < 2 * seconds / 3 else 2)
            frames.append((t, object_image(state, seed + i), state))
            continue
        scene = int(t // 2) if kind == "scene_cuts" else 0
        frames.append((t, scene_image(scene, t, seed=seed + i, move=(kind == "moving")), scene))
    return frames
