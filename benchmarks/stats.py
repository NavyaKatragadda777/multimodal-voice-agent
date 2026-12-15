"""Small statistics + result-writing helpers shared by the benchmarks."""
from __future__ import annotations

import csv
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Iterable, Optional


def percentile(values: list[float], p: float) -> Optional[float]:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarize(values: Iterable[float]) -> dict:
    vals = [float(x) for x in values if x is not None]
    if not vals:
        return {"n": 0}
    r = lambda x: None if x is None else round(x, 2)  # noqa: E731
    return {"n": len(vals), "mean": r(statistics.fmean(vals)), "median": r(statistics.median(vals)),
            "p95": r(percentile(vals, 95)), "min": r(min(vals)), "max": r(max(vals)),
            "stdev": r(statistics.stdev(vals)) if len(vals) > 1 else 0.0}


def environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "processor": platform.processor() or platform.machine()}
    try:
        import psutil
        env["cpu_count"] = psutil.cpu_count()
        env["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    return env


def write_results(out_dir: str | Path, name: str, rows: list[dict], summary: dict,
                  stamp: bool = False) -> tuple[Path, Path]:
    """Write ``name.csv`` and ``name.json`` (overwriting; ``stamp=True`` appends a timestamp)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if stamp:
        name = f"{name}_{time.strftime('%Y%m%d-%H%M%S')}"
    summary = {"generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), **summary}
    csv_path = out / f"{name}.csv"
    json_path = out / f"{name}.json"
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})
    else:
        csv_path.write_text("")
    json_path.write_text(json.dumps({"summary": summary, "environment": environment(),
                                     "rows": rows}, indent=2))
    return csv_path, json_path
