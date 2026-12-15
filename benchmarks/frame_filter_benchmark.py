"""Phase 2 benchmark: dynamic visual buffering.

Synthetic webcam-like sequences (JPEG, sensor noise) with known ground truth:

* static      - one scene, only sensor noise           => ideally keep ~1 frame
* moving      - one scene with a moving object          => keep a sample of the motion
* scene_cuts  - new scene every 2 s                     => every scene must be retained
* object_appears - a small object (~2 % of the frame) is held up, then changes
                colour                                  => both events must be retained

Reports captured / processed / kept / discard %, mean filter time per frame
(real, measured), scene retention and the longest gap between a scene cut and
its first kept frame. Also sweeps the main thresholds.

    python -m benchmarks.frame_filter_benchmark
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.fixtures import video_sequence  # noqa: E402
from benchmarks.stats import write_results  # noqa: E402
from config import settings  # noqa: E402
from vision.frame_filter import FrameFilter, FrameFilterConfig  # noqa: E402


def evaluate(kind: str, cfg: FrameFilterConfig, seconds: float, fps: int) -> dict:
    seq = video_sequence(kind, seconds, fps)
    ff = FrameFilter(cfg)
    first_seen: dict[int, float] = {}
    scene_start: dict[int, float] = {}
    for t, jpeg, scene in seq:
        scene_start.setdefault(scene, t)
        d = ff.process(jpeg, t)
        if d.kept and scene not in first_seen:
            first_seen[scene] = t
    st = ff.stats()
    scenes = set(scene_start)
    lag = [first_seen[s] - scene_start[s] for s in first_seen]
    return {
        "sequence": kind, "fps": fps, "seconds": seconds,
        "sample_fps": cfg.sample_fps, "similarity_threshold": cfg.similarity_threshold,
        "scene_threshold": cfg.scene_threshold, "dup_hamming": cfg.dup_hamming,
        "local_threshold": cfg.local_threshold,
        "captured": st["captured"], "processed": st["processed"], "kept": st["kept"],
        "discard_pct": st["discard_pct"], "avg_filter_ms": st["avg_process_ms"],
        "avg_ms_per_processed": round(ff.total_process_ms / max(1, st["processed"]), 3),
        "scene_retention_pct": round(100 * len(first_seen) / len(scenes), 1),
        "timely_retention_pct": round(100 * sum(1 for x in lag if x <= 1.0) / len(scenes), 1),
        "max_scene_detect_lag_s": round(max(lag), 3) if lag else None,
        "semantic_kept": st["semantic_kept"],
        "pixel_only_events": st["reasons"].get("lighting_change", 0) + st["reasons"].get("camera_motion", 0),
        "reasons": st["reasons"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--out", default=settings.metrics_dir)
    a = ap.parse_args()
    base = FrameFilterConfig(settings.video_sample_fps, settings.frame_dup_hamming,
                             settings.frame_similarity_threshold, settings.frame_scene_threshold,
                             settings.frame_keepalive_s, settings.frame_local_threshold)
    seqs = ("static", "moving", "scene_cuts", "object_appears", "corner_object", "lighting",
            "lighting_object", "camera_pan", "repeated")
    rows = [evaluate(k, base, a.seconds, a.fps) for k in seqs]
    import dataclasses  # ablation: the previous (global-only) filter
    for k in seqs:
        v2 = dataclasses.replace(base, grid=4, lighting_compensation=False, max_keep_rate=0.0,
                                 pan_keep_frac=0.0, min_sample_fps=0.0)
        r = evaluate(k, v2, a.seconds, a.fps)
        r["variant"] = "v2 (local diff, no compensation/motion model/caps)"
        r["sweep"] = True
        rows.append(r)
    # parameter sweep
    for sfps in (2.0, 10.0):
        for sim in (0.02, 0.08):
            cfg = FrameFilterConfig(sfps, base.dup_hamming, sim, base.scene_threshold, base.keepalive_s)
            for k in ("moving", "scene_cuts"):
                r = evaluate(k, cfg, a.seconds, a.fps)
                r["sweep"] = True
                rows.append(r)
    for r in rows:
        r.setdefault("variant", "sweep" if r.get("sweep") else "default (local+upgrade)")
    default_rows = [r for r in rows if not r.get("sweep")]
    ablation = {r["sequence"]: {"kept": r["kept"], "scene_retention_pct": r["scene_retention_pct"],
                                "timely_retention_pct": r["timely_retention_pct"],
                                "max_scene_detect_lag_s": r["max_scene_detect_lag_s"]}
                for r in rows if r["variant"].startswith("v2")}
    summary = {
        "measurement": "real filter timing on synthetic JPEG sequences (not mock)",
        "default_config": base.__dict__,
        "per_sequence": {r["sequence"]: {k: r[k] for k in ("captured", "processed", "kept",
                                                           "discard_pct", "avg_filter_ms",
                                                           "scene_retention_pct", "timely_retention_pct",
                                                           "max_scene_detect_lag_s")}
                         for r in default_rows},
        "ablation_v2_filter": ablation,
        "overall_discard_pct": round(100 * (1 - sum(r["kept"] for r in default_rows)
                                            / sum(r["captured"] for r in default_rows)), 2),
    }
    csv_p, json_p = write_results(a.out, "frame_filter_results", rows, summary)
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {csv_p}\nwrote {json_p}")


if __name__ == "__main__":
    main()
