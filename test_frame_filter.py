"""Frame filtering / visual buffer tests."""
from __future__ import annotations

import asyncio

from benchmarks.fixtures import scene_image, video_sequence
from ingestion.video_stream import VideoIngestor
from vision.frame_filter import FrameFilter, FrameFilterConfig, VisualBuffer


def run(kind: str, cfg: FrameFilterConfig | None = None, seconds: float = 10, fps: int = 15):
    ff = FrameFilter(cfg or FrameFilterConfig(sample_fps=0, keepalive_s=100))
    kept_scenes = set()
    for t, jpeg, scene in video_sequence(kind, seconds, fps):
        d = ff.process(jpeg, t)
        if d.kept:
            kept_scenes.add(scene)
    return ff, kept_scenes


def test_static_scene_mostly_discarded():
    ff, _ = run("static")
    st = ff.stats()
    assert st["discard_pct"] > 90, st
    assert st["kept"] >= 1


def test_scene_cuts_all_retained():
    ff, kept = run("scene_cuts")
    assert kept == set(range(5))  # 10 s, new scene every 2 s
    assert ff.reasons["scene_change"] >= 4
    assert ff.stats()["discard_pct"] > 50


def test_motion_is_retained_more_than_static():
    static, _ = run("static")
    moving, _ = run("moving")
    assert moving.kept > static.kept


def test_rate_limit():
    ff = FrameFilter(FrameFilterConfig(sample_fps=2, keepalive_s=100))
    for i in range(30):  # 30 frames over 1 s
        ff.process(scene_image(i % 5, 0, seed=i), t=i / 30)
    assert ff.processed <= 3
    assert ff.reasons["rate_limited"] >= 27


def test_keepalive_forces_periodic_frame():
    ff = FrameFilter(FrameFilterConfig(sample_fps=0, keepalive_s=1.0))
    for i in range(50):
        ff.process(scene_image(0, 0, seed=i), t=i * 0.1)  # same scene, sensor noise only
    assert ff.reasons["keepalive"] >= 3


def test_byte_identical_frames_skipped_without_decoding():
    ff = FrameFilter(FrameFilterConfig(sample_fps=0, keepalive_s=1.0))
    jpeg = scene_image(0, 0, seed=1, noise=0)
    for i in range(50):
        ff.process(jpeg, t=i * 0.1)
    assert ff.reasons["repeat"] == 49 and ff.processed == 1


def test_bounded_buffer_and_selection():
    buf = VisualBuffer(maxlen=3)
    ff = FrameFilter(FrameFilterConfig(sample_fps=0, keepalive_s=100), buf)
    for s in range(6):
        ff.process(scene_image(s, 0), t=float(s))
    assert len(buf) == 3
    sel = buf.select_frames(2)
    assert sel[-1] is buf.latest() and len(sel) == 2
    assert [f.t for f in sel] == sorted(f.t for f in sel)


def test_decode_error_is_handled():
    ff = FrameFilter()
    d = ff.process(b"\xff\xd8not-a-jpeg", 0.0)
    assert not d.kept and d.reason == "decode_error"


async def test_video_ingestor_drops_oldest_when_full():
    ff = FrameFilter(FrameFilterConfig(sample_fps=0))
    ing = VideoIngestor(ff, queue_size=2)
    for i in range(10):  # not started => queue fills
        ing.push(scene_image(i % 3, 0))
    assert ing.stats.dropped_queue == 8
    assert not ing.push(b"garbage")
    assert ing.stats.malformed == 1
    ing.start()
    await asyncio.sleep(0.3)
    await ing.stop()
    assert ff.captured == 2


def test_small_object_appearing_is_retained():
    """A ~2 % object appearing / changing colour must not be discarded as 'similar'."""
    ff, kept = run("object_appears", FrameFilterConfig(sample_fps=5, keepalive_s=100))
    assert kept == {0, 1, 2}, ff.reasons
    assert ff.reasons["local_change"] >= 2
    assert ff.stats()["discard_pct"] > 90


def test_global_only_filter_misses_small_object():
    """Documents why the local check exists: with it disabled the events are lost."""
    ff, kept = run("object_appears", FrameFilterConfig(sample_fps=5, keepalive_s=100, local_threshold=9.0))
    assert kept != {0, 1, 2}


def test_sharper_frame_upgrades_buffer():
    from PIL import Image, ImageFilter
    import io
    from benchmarks.fixtures import scene_image as si

    def blur(jpeg, r):
        b = io.BytesIO()
        Image.open(io.BytesIO(jpeg)).filter(ImageFilter.GaussianBlur(r)).save(b, "JPEG", quality=85)
        return b.getvalue()
    ff = FrameFilter(FrameFilterConfig(sample_fps=0, keepalive_s=100))
    base = si(3, 0, seed=1, noise=0)
    ff.process(blur(base, 1.5), 0.0)
    d = ff.process(base, 0.2)
    assert d.reason == "sharper_upgrade" and ff.buffer.latest().reason == "sharper_upgrade"
    assert len(ff.buffer) == 1


# ---------------------------------------------------------------- v3 cascade
def run_default(kind, seconds=20, fps=15):
    """Default (production) config: adaptive sampling, caps, compensation."""
    ff = FrameFilter(FrameFilterConfig())
    first_kept: dict[int, float] = {}
    starts: dict[int, float] = {}
    for t, jpeg, sid in video_sequence(kind, seconds, fps):
        starts.setdefault(sid, t)
        d = ff.process(jpeg, t)
        if d.kept and sid not in first_kept:
            first_kept[sid] = t
    lags = {sid: first_kept[sid] - starts[sid] for sid in first_kept}
    return ff, starts, lags


def test_small_object_in_corner_kept_promptly():
    ff, starts, lags = run_default("corner_object")
    assert set(lags) == set(starts) and lags[1] <= 0.6, (lags, ff.reasons)
    assert ff.reasons["local_change"] >= 1


def test_lighting_change_is_not_new_visual_information():
    ff, _, _ = run_default("lighting")
    assert ff.reasons["lighting_change"] >= 5
    assert ff.reasons["scene_change"] == 0 and ff.reasons["changed"] == 0
    assert ff.stats()["semantic_kept"] == 1  # only the first frame


def test_object_appearing_during_lighting_change_still_kept():
    ff, starts, lags = run_default("lighting_object")
    assert 1 in lags and lags[1] <= 0.6


def test_camera_pan_keeps_one_frame_per_new_view_not_every_frame():
    ff, starts, lags = run_default("camera_pan")
    assert ff.reasons["camera_motion"] > ff.reasons["camera_moved"] >= 8
    assert ff.kept <= 20  # v2 kept 66 frames for this pan
    # a kept frame every ~quarter view: at most one quarter-view id is first seen in the next keep
    assert max(lags.values()) <= 1.5 and len(lags) >= len(starts) - 1


def test_moving_object_capped_but_retained():
    ff, _, _ = run_default("moving")
    assert ff.kept <= 2.0 * 20 + 2  # max_keep_rate = 2/s over 20 s
    assert ff.kept >= 10 and ff.reasons["rate_capped"] > 0


def test_static_scene_uses_adaptive_low_rate():
    ff, _, _ = run_default("static")
    assert ff.processed <= 2.5 * 20  # ~2 fps evaluation when nothing changes (max 5 fps)
    assert ff.stats()["discard_pct"] > 95


def test_repeated_frames_cost_no_decode():
    ff, starts, lags = run_default("repeated")
    assert ff.reasons["repeat"] >= 280 and ff.processed <= 3 and set(lags) == {0, 1}


def test_ssim_and_residual_helpers():
    import numpy as np
    from vision.frame_filter import phase_shift, photometric_residual, ssim
    rng = np.random.default_rng(0)
    a = rng.random((48, 64)).astype(np.float32)
    assert ssim(a, a) == 1.0 or abs(ssim(a, a) - 1.0) < 1e-6
    assert ssim(a, rng.random((48, 64)).astype(np.float32)) < 0.2
    rgb = rng.random((48, 64, 3)).astype(np.float32)
    res, lighting = photometric_residual(rgb, rgb * 0.6 + 0.05)
    assert lighting and res.mean() < 1e-4  # pure gain/offset change explained away
    shifted = np.roll(a, (0, 5), axis=(0, 1))
    dy, dx, conf = phase_shift(a, shifted)
    assert (dy, dx) == (0.0, 5.0) and conf > 0.3
