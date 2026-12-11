"""Time the simulation engine on the live season.

Usage: python -m scripts.benchmark [--max 1000000] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ARTIFACT_DIR, SIM_COUNTS  # noqa: E402
from src.data_loader import load_data  # noqa: E402
from src.models import ModelBundle  # noqa: E402
from src.pipeline import build_context  # noqa: E402
from src.simulation import default_workers, run_simulation  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=None, help="default: 1 below 50k sims, else CPUs - 1 (max 8)")
    args = ap.parse_args()
    data = load_data()
    models = ModelBundle.load()
    ctx = build_context(data, models)
    inputs = ctx.inputs(models.default)
    run_simulation(inputs, 1_000, seed=0, workers=1)  # warm-up

    rows = []
    for n in [c for c in SIM_COUNTS if c <= args.max]:
        configs = [("single process", 1)]
        w = args.workers if args.workers is not None else default_workers(n)
        if w > 1:
            configs.append((f"{w} processes", w))
        for label, workers in configs:
            if n >= 1_000_000 and workers == 1 and args.max >= 1_000_000 and default_workers(n) > 1:
                continue  # skip the very slow single-process 1M run unless asked
            t = time.perf_counter()
            s = run_simulation(inputs, n, seed=1, workers=workers)
            secs = time.perf_counter() - t
            rows.append({"simulations": n, "mode": label, "seconds": round(secs, 2),
                         "seasons_per_second": round(n / secs), "tiebreaker_path_share": round(s.slow_fraction_sum / n, 3)})
            print(f"{n:>9,}  {label:<16} {secs:8.2f}s  {n / secs:>9,.0f} seasons/s")
    meta = {"cpu": platform.processor() or platform.machine(), "cpus": os.cpu_count(), "python": platform.python_version(),
            "season": data.current_season, "games_remaining": int((~ctx.sched.completed).sum()),
            "model": models.default, "results": rows}
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "benchmarks.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
