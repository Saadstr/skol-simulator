"""Train, backtest and save all models.

Usage: python -m scripts.train [--refresh]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_data  # noqa: E402
from src.training import train_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="force a data download")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    t = time.time()
    bundle = load_data(force_refresh=args.refresh)
    for w in bundle.warnings:
        logging.warning(w)
    mb = train_all(bundle)
    ev = mb.evaluation
    print(f"\nTrained in {time.time() - t:.0f}s. Default model: {mb.default}")
    print(f"Pooled backtest {ev['complete_backtest_seasons'][0]}-{ev['complete_backtest_seasons'][-1]}:")
    for m, r in ev["pooled"].items():
        print(f"  {m:9s} n={r['n']} acc={r['accuracy']:.3f} logloss={r['log_loss']:.4f} "
              f"brier={r['brier']:.4f} auc={r['roc_auc']:.3f}")


if __name__ == "__main__":
    main()
