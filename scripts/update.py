"""Daily pipeline: refresh data, retrain (Elo + features + models), simulate, save artifacts.

Usage: python -m scripts.update [--sims 100000] [--seed 1961] [--no-retrain]

Writes small, commit-friendly artifacts:
  data/artifacts/projections.csv     one row per team
  data/artifacts/projections.json    run metadata
  models/evaluation.json             backtest metrics (from training)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ARTIFACT_DIR, MODEL_DIR  # noqa: E402
from src.data_loader import current_standings, load_data  # noqa: E402
from src.models import ModelBundle  # noqa: E402
from src.pipeline import build_context  # noqa: E402
from src.reports import team_table  # noqa: E402
from src.simulation import run_simulation  # noqa: E402
from src.training import train_all  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=1961)
    ap.add_argument("--no-retrain", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("update")

    data = load_data(force_refresh=True)
    if data.warnings:
        # a refresh failure must fail the job rather than silently publishing stale projections
        for w in data.warnings:
            log.error(w)
        return 2
    done = data.season_games["home_score"].notna().sum()
    log.info("Season %s: %s completed games, data at %s", data.current_season, done, data.last_updated)

    path = MODEL_DIR / "model_bundle.joblib"
    if args.no_retrain and path.exists():
        models = ModelBundle.load(path)
    else:
        models = train_all(data)  # train_all logs its own progress

    ctx = build_context(data, models)
    t = time.perf_counter()
    summary = run_simulation(ctx.inputs(models.default), args.sims, seed=args.seed)
    secs = time.perf_counter() - t

    table = team_table(summary, ctx.league)
    cur = current_standings(data).set_index("team")[["w", "l", "t"]]
    table = table.join(cur, on="team")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(ARTIFACT_DIR / "projections.csv", index=False)
    meta = {
        "season": data.current_season,
        "data_updated": data.last_updated,
        "completed_games": int(done),
        "model": models.default,
        "simulations": summary.n,
        "seed": args.seed,
        "seconds": round(secs, 2),
        "trained_through": models.trained_through,
        "checks": {
            "champion_sum": float(summary.reach[:, 5].sum()),
            "super_bowl_sum": float(summary.reach[:, 4].sum()),
            "playoff_sum": float(summary.reach[:, 1].sum()),
        },
    }
    (ARTIFACT_DIR / "projections.json").write_text(json.dumps(meta, indent=2))
    c = meta["checks"]
    ok = abs(c["champion_sum"] - 1) < 1e-9 and abs(c["super_bowl_sum"] - 2) < 1e-9 and abs(c["playoff_sum"] - 14) < 1e-9
    log.info("Simulated %s seasons in %.1fs; invariants %s", summary.n, secs, "OK" if ok else "FAILED")
    top = table.sort_values("champion", ascending=False).head(5)
    for _, r in top.iterrows():
        log.info("  %-4s playoffs %.3f  title %.3f", r["team"], r["playoffs"], r["champion"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
