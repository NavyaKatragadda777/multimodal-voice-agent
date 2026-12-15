"""Dynamic video frame filtering.

Most webcam frames are redundant for a conversation. Each frame passes a cheap
cascade on a 64x48 thumbnail (about 1 ms in total):

0. Byte-identical repeat  - skipped without decoding (hash of the JPEG bytes).
1. Adaptive rate gate     - evaluates up to ``sample_fps`` frames/s while the scene
                            is active, dropping to ``min_sample_fps`` when it is static.
2. Photometric compensation - per-channel gain/offset fit (current ≈ a·reference + b).
   The *residual* after compensation measures content change; the raw difference
   does not. A pure lighting change (dimming, auto-exposure) leaves a small residual
   and is labelled ``lighting_change``: not new visual information.
3. Duplicate              - dHash distance and tiny residual.
4. Scene change           - colour-histogram distance with low structural similarity
                            (SSIM on the grey thumbnail), so lighting is excluded.
5. Camera motion          - phase correlation finds a global shift; if the shifted
                            reference explains the frame, it is camera motion. A
                            frame is kept only after a quarter-frame of new content
                            has entered (``camera_moved``), not on every pan step.
6. Local change           - the largest compensated residual over overlapping
                            1/8-frame windows. A small object appearing in a
                            corner is kept even though the frame is globally similar.
7. Global change          - large compensated residual (an object moving or a person
                            turning).
8. Keep-rate cap          - at most ``max_keep_rate`` content-change frames per second,
                            so continuous motion cannot flood the buffer or the VLM.
                            Scene changes bypass the cap.
9. Keep-alive and sharper upgrade (within 0.6 s, a sharper similar frame replaces
   the buffered one).

Reasons are grouped: ``SEMANTIC_REASONS`` (new visual information) vs maintenance
(keepalive, sharper_upgrade) vs pixel-only (lighting_change, camera_motion,
duplicate, similar, rate_capped, repeat). Benchmarks score semantic retention
against ground-truth events, separately from pixel similarity.
"""
from __future__ import annotations

import hashlib
import io
import itertools
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

THUMB = (64, 48)
_ids = itertools.count(1)
SEMANTIC_REASONS = {"first", "scene_change", "local_change", "changed", "camera_moved"}


@dataclass
class FrameFeatures:
    gray: np.ndarray  # float32 [0,1], THUMB
    rgb: np.ndarray  # float32 [0,1], THUMB x 3 (for colour-aware local change)
    dhash: int
    hist: np.ndarray  # normalised colour histogram
    sharpness: float
    brightness: float
    mean_rgb: tuple[float, float, float]


@dataclass
class KeptFrame:
    id: int
    t: float
    jpeg: bytes
    features: FrameFeatures
    reason: str
    scene_change: bool
    width: int
    height: int


@dataclass
class FrameDecision:
    kept: bool
    reason: str
    process_ms: float
    frame: Optional[KeptFrame] = None
    diff: float = 0.0
    hist_dist: float = 0.0
    hamming: int = 0
    local_diff: float = 0.0
    ssim: float = 1.0
    shift: tuple[float, float] = (0.0, 0.0)


def _dhash(gray_small: np.ndarray) -> int:
    img = Image.fromarray((gray_small * 255).astype(np.uint8)).resize((9, 8), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def max_window_mean(a: np.ndarray, wh: int, ww: int) -> float:
    """Largest mean over (wh x ww) windows at half-window stride (integral image)."""
    ii = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sh, sw = max(1, wh // 2), max(1, ww // 2)
    ys = np.arange(0, a.shape[0] - wh + 1, sh)
    xs = np.arange(0, a.shape[1] - ww + 1, sw)
    y0, x0 = np.meshgrid(ys, xs, indexing="ij")
    sums = ii[y0 + wh, x0 + ww] - ii[y0, x0 + ww] - ii[y0 + wh, x0] + ii[y0, x0]
    return float(sums.max() / (wh * ww))


def ssim(x: np.ndarray, y: np.ndarray, win: int = 7) -> float:
    """Mean SSIM (Wang et al. 2004) with uniform win x win windows, via integral images."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2

    def box(a: np.ndarray) -> np.ndarray:
        ii = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return (ii[win:, win:] - ii[:-win, win:] - ii[win:, :-win] + ii[:-win, :-win]) / (win * win)
    mx, my = box(x), box(y)
    vx = box(x * x) - mx * mx
    vy = box(y * y) - my * my
    cxy = box(x * y) - mx * my
    s = ((2 * mx * my + C1) * (2 * cxy + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2))
    return float(s.mean())


def photometric_residual(ref: np.ndarray, cur: np.ndarray) -> tuple[np.ndarray, bool]:
    """Per-channel least-squares gain/offset fit (cur ≈ a*ref + b).

    Returns (residual, lighting_like). Lighting / exposure / white-balance changes
    scale the channels *similarly*; repainting the scene (a new background) needs very
    different per-channel gains or large offsets. Only lighting-like fits are used
    for compensation; otherwise the raw difference is returned (content change).
    """
    gains, offs, fits = [], [], []
    for c in range(ref.shape[2]):
        r, k = ref[..., c], cur[..., c]
        vr = float(r.var())
        a = float(np.clip(((r - r.mean()) * (k - k.mean())).mean() / vr, 0.3, 3.0)) if vr > 1e-5 else 1.0
        b = float(k.mean() - a * r.mean())
        gains.append(a); offs.append(b); fits.append(a * r + b)
    lighting_like = max(gains) / min(gains) <= 1.6 and max(abs(o) for o in offs) <= 0.2
    if lighting_like:
        res = np.mean([np.abs(cur[..., c] - fits[c]) for c in range(ref.shape[2])], axis=0)
    else:
        res = np.abs(cur - ref).mean(axis=2)
    return res.astype(np.float32), lighting_like


_HANN = np.outer(np.hanning(THUMB[1]), np.hanning(THUMB[0])).astype(np.float32)


def phase_shift(ref: np.ndarray, cur: np.ndarray) -> tuple[float, float, float]:
    """Global translation (dy, dx) of cur relative to ref by phase correlation, plus
    the correlation peak height (confidence, ~1 for a pure shift, ~0 for noise)."""
    a = (ref - ref.mean()) * _HANN
    b = (cur - cur.mean()) * _HANN
    R = np.fft.fft2(b) * np.conj(np.fft.fft2(a))
    R /= np.abs(R) + 1e-9
    r = np.fft.ifft2(R).real
    py, px = np.unravel_index(int(np.argmax(r)), r.shape)
    h, w = r.shape
    dy = py - h if py > h // 2 else py
    dx = px - w if px > w // 2 else px
    return float(dy), float(dx), float(r.max())


def shifted_residual(ref: np.ndarray, cur: np.ndarray, dy: int, dx: int) -> float:
    """Mean |cur - ref shifted by (dy, dx)| over the overlapping region."""
    h, w = ref.shape[:2]
    y0, y1 = max(0, dy), min(h, h + dy)
    x0, x1 = max(0, dx), min(w, w + dx)
    if y1 - y0 < h // 2 or x1 - x0 < w // 2:
        return 1.0
    return float(np.abs(cur[y0:y1, x0:x1] - ref[y0 - dy:y1 - dy, x0 - dx:x1 - dx]).mean())


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def extract_features(jpeg: bytes) -> tuple[FrameFeatures, int, int]:
    img = Image.open(io.BytesIO(jpeg))
    w, h = img.size
    img.draft("RGB", (THUMB[0] * 2, THUMB[1] * 2))  # fast JPEG DCT downscale
    rgb = np.asarray(img.convert("RGB").resize(THUMB, Image.BILINEAR), dtype=np.float32) / 255.0
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    q = np.clip((rgb * 4).astype(np.int32), 0, 3)  # 4 bins/channel => 64 bins
    idx = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
    hist = np.bincount(idx.ravel(), minlength=64).astype(np.float32)
    hist /= hist.sum()
    lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
           + gray[1:-1, :-2] + gray[1:-1, 2:])
    m = rgb.reshape(-1, 3).mean(0)
    return (
        FrameFeatures(gray=gray, rgb=rgb, dhash=_dhash(gray), hist=hist,
                      sharpness=float(lap.var()), brightness=float(gray.mean()),
                      mean_rgb=(float(m[0]), float(m[1]), float(m[2]))),
        w, h,
    )


@dataclass
class FrameFilterConfig:
    sample_fps: float = 5.0
    dup_hamming: int = 4
    similarity_threshold: float = 0.04
    scene_threshold: float = 0.35
    keepalive_s: float = 5.0
    local_threshold: float = 0.08
    grid: int = 8  # local windows are (1/grid) of the frame per side, half-window stride
    upgrade_window_s: float = 0.6
    upgrade_ratio: float = 1.25
    min_sample_fps: float = 2.0  # adaptive sampling floor for static scenes
    max_keep_rate: float = 2.0  # content-change frames kept per second (scene changes exempt)
    pan_keep_frac: float = 0.25  # keep a frame after the camera moved this fraction of the frame
    lighting_compensation: bool = True


class VisualBuffer:
    """Bounded buffer of kept frames (oldest evicted first)."""

    def __init__(self, maxlen: int = 8) -> None:
        self._frames: deque[KeptFrame] = deque(maxlen=maxlen)
        self._lock = threading.Lock()  # filter runs in a worker thread

    def add(self, f: KeptFrame) -> None:
        with self._lock:
            self._frames.append(f)

    def __len__(self) -> int:
        return len(self._frames)

    def latest(self) -> Optional[KeptFrame]:
        return self._frames[-1] if self._frames else None

    def replace_last(self, f: KeptFrame) -> None:
        with self._lock:
            if self._frames:
                self._frames[-1] = f

    def frames(self) -> list[KeptFrame]:
        with self._lock:
            return list(self._frames)

    def select_frames(self, k: int = 2, t_start: Optional[float] = None,
                      t_end: Optional[float] = None, pre_s: float = 1.0) -> list[KeptFrame]:
        """Pick up to k informative frames: latest, latest scene change, sharpest.

        With a turn window [t_start - pre_s, t_end] (server clock), frames captured
        while the user was speaking are preferred, so the reply is about what was in
        view during the question, not what arrived afterwards. If no frame falls in
        the window, the nearest earlier frame is used (the scene did not change).
        """
        frames = self.frames()
        if t_start is not None and frames:
            end = t_end if t_end is not None else float("inf")
            win = [f for f in frames if t_start - pre_s <= f.t <= end]
            if not win:
                before = [f for f in frames if f.t < t_start - pre_s]
                win = before[-1:] or [min(frames, key=lambda f: abs(f.t - t_start))]
            frames = win
        if not frames or k <= 0:
            return []
        chosen: list[KeptFrame] = [frames[-1]]
        scene = [f for f in frames[:-1] if f.scene_change]
        if scene and len(chosen) < k:
            chosen.append(scene[-1])
        rest = sorted((f for f in frames if f not in chosen),
                      key=lambda f: f.features.sharpness, reverse=True)
        for f in rest:
            if len(chosen) >= k:
                break
            chosen.append(f)
        return sorted(chosen, key=lambda f: f.t)


@dataclass
class FrameFilter:
    config: FrameFilterConfig = field(default_factory=FrameFilterConfig)
    buffer: VisualBuffer = field(default_factory=VisualBuffer)

    def __post_init__(self) -> None:
        self._last_eval_t: Optional[float] = None
        self._last_kept: Optional[KeptFrame] = None
        self._last_digest: Optional[bytes] = None
        self._activity = 0.0
        self._pan_px = 0.0
        self._last_shift: tuple[float, float] = (0.0, 0.0)
        self.captured = 0
        self.processed = 0  # frames that went through feature extraction
        self.kept = 0
        self.reasons: Counter[str] = Counter()
        self.total_process_ms = 0.0

    def process(self, jpeg: bytes, t: Optional[float] = None) -> FrameDecision:
        t = t if t is not None else time.perf_counter()
        t0 = time.perf_counter()
        self.captured += 1
        cfg = self.config
        digest = hashlib.blake2b(jpeg, digest_size=16).digest()
        if digest == self._last_digest:
            return self._decide(False, "repeat", t0)  # byte-identical: no decode needed
        if self._last_eval_t is not None and cfg.sample_fps > 0:
            fps = cfg.sample_fps if self._activity > 0.2 or cfg.min_sample_fps <= 0 \
                else min(cfg.sample_fps, cfg.min_sample_fps)
            if (t - self._last_eval_t) < (1.0 / fps) - 1e-6:
                return self._decide(False, "rate_limited", t0)
        self._last_eval_t = t
        self._last_digest = digest
        try:
            feats, w, h = extract_features(jpeg)
        except Exception:
            return self._decide(False, "decode_error", t0)
        self.processed += 1
        last = self._last_kept
        if last is None:
            return self._keep(jpeg, t, feats, w, h, "first", True, t0)
        ref = last.features
        ham = hamming(feats.dhash, ref.dhash)
        raw = float(np.abs(feats.gray - ref.gray).mean())
        if cfg.lighting_compensation:
            res, _ = photometric_residual(ref.rgb, feats.rgb)
        else:
            res = np.abs(feats.rgb - ref.rgb).mean(axis=2)
        global_res = float(res.mean())
        local = max_window_mean(res, max(2, THUMB[1] // cfg.grid), max(2, THUMB[0] // cfg.grid))
        hdist = float(0.5 * np.abs(feats.hist - ref.hist).sum())
        sim = ssim(ref.gray, feats.gray)
        keepalive = (t - last.t) >= cfg.keepalive_s
        capped = cfg.max_keep_rate > 0 and (t - last.t) < 1.0 / cfg.max_keep_rate
        content = global_res >= cfg.similarity_threshold or local >= cfg.local_threshold
        lighting_only = raw >= cfg.similarity_threshold and not content
        shift = (0.0, 0.0)
        reason: Optional[str] = None
        scene = False
        # colour distribution changed *and* it is not explained by lighting (content residual)
        if hdist >= cfg.scene_threshold and content:
            reason, scene = "scene_change", True
        elif content and global_res >= cfg.similarity_threshold:
            dy, dx, conf = phase_shift(ref.gray, feats.gray)
            if conf > 0.15 and (abs(dy) + abs(dx)) >= 1 and \
                    shifted_residual(ref.gray, feats.gray, int(dy), int(dx)) < cfg.similarity_threshold:
                shift = (dy, dx)  # explained by camera motion
                self._pan_px = max(abs(dx) / THUMB[0], abs(dy) / THUMB[1])
                settled = shift == self._last_shift and self._pan_px >= 0.05  # camera stopped
                reason = "camera_moved" if (self._pan_px >= cfg.pan_keep_frac or settled) else "camera_motion"
            else:
                reason = "changed"
        elif content:
            reason = "local_change"
        self._last_shift = shift
        if reason in ("changed", "local_change", "camera_moved") and capped:
            reason = "rate_capped"
        self._activity = 0.7 * self._activity + 0.3 * (1.0 if reason in
                                                       ("changed", "local_change", "camera_moved",
                                                        "camera_motion", "rate_capped") else 0.0)
        if reason in ("scene_change", "changed", "local_change", "camera_moved"):
            d = self._keep(jpeg, t, feats, w, h, reason, scene, t0)
        elif keepalive:
            d = self._keep(jpeg, t, feats, w, h, "keepalive", False, t0)
        elif reason in ("camera_motion", "rate_capped"):
            d = self._decide(False, reason, t0)
        elif lighting_only:
            d = self._decide(False, "lighting_change", t0)
        elif (t - last.t) <= cfg.upgrade_window_s and \
                feats.sharpness > ref.sharpness * cfg.upgrade_ratio:
            f = KeptFrame(next(_ids), t, jpeg, feats, "sharper_upgrade", last.scene_change, w, h)
            self.buffer.replace_last(f)
            self._last_kept = f
            d = self._decide(False, "sharper_upgrade", t0, f)
        else:
            d = self._decide(False, "duplicate" if ham <= cfg.dup_hamming else "similar", t0)
        d.diff, d.hist_dist, d.hamming, d.local_diff, d.ssim, d.shift = raw, hdist, ham, local, sim, shift
        return d

    def _decide(self, kept: bool, reason: str, t0: float,
                frame: Optional[KeptFrame] = None) -> FrameDecision:
        ms = (time.perf_counter() - t0) * 1000
        self.total_process_ms += ms
        self.reasons[reason] += 1
        return FrameDecision(kept, reason, ms, frame)

    def _keep(self, jpeg: bytes, t: float, feats: FrameFeatures, w: int, h: int,
              reason: str, scene: bool, t0: float) -> FrameDecision:
        f = KeptFrame(next(_ids), t, jpeg, feats, reason, scene, w, h)
        self._last_kept = f
        self._pan_px = 0.0
        self.buffer.add(f)
        self.kept += 1
        return self._decide(True, reason, t0, f)

    def stats(self) -> dict:
        discarded = self.captured - self.kept
        return {
            "captured": self.captured,
            "processed": self.processed,
            "kept": self.kept,
            "discarded": discarded,
            "discard_pct": round(100.0 * discarded / self.captured, 2) if self.captured else 0.0,
            "avg_process_ms": round(self.total_process_ms / self.captured, 3) if self.captured else 0.0,
            "reasons": dict(self.reasons),
            "semantic_kept": sum(v for k, v in self.reasons.items() if k in SEMANTIC_REASONS),
            "buffer_len": len(self.buffer),
        }
