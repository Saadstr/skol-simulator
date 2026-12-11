"""What-if scenarios: forced game outcomes and before/after comparisons.

Results under a scenario are *conditional* probabilities: P(outcome | the forced
results happen). Both runs use the same seed, so unforced games share random
numbers (common random numbers), which makes the differences far less noisy than
two independent runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulation import SimSummary
from .standings import League, Schedule

VALID = {"home", "away", "tie"}


def clean_forced(sched: Schedule, forced: dict[str, str]) -> dict[str, str]:
    """Drop 'simulate' entries and validate the rest."""
    out = {}
    remaining = {g for g, done in zip(sched.game_id, sched.completed) if not done}
    for gid, v in forced.items():
        if v in (None, "", "sim"):
            continue
        if v not in VALID:
            raise ValueError(f"Invalid outcome {v!r} for {gid}")
        if gid not in remaining:
            raise ValueError(f"{gid} is not a remaining regular-season game")
        out[gid] = v
    return out


def scenario_key(forced: dict[str, str]) -> tuple:
    return tuple(sorted(forced.items()))


def modal_seed(summary: SimSummary) -> np.ndarray:
    return summary.seed_counts.argmax(axis=1)


def compare(base: SimSummary, scen: SimSummary, league: League) -> pd.DataFrame:
    rb, rs = base.reach, scen.reach
    df = pd.DataFrame(
        {
            "team": league.teams,
            "conf": ["AFC" if c == 0 else "NFC" for c in league.conf],
            "playoff_before": rb[:, 1],
            "playoff_after": rs[:, 1],
            "division_before": base.seed_counts[:, 1:5].sum(1) / base.n,
            "division_after": scen.seed_counts[:, 1:5].sum(1) / scen.n,
            "top_seed_before": base.seed_counts[:, 1] / base.n,
            "top_seed_after": scen.seed_counts[:, 1] / scen.n,
            "sb_before": rb[:, 5],
            "sb_after": rs[:, 5],
            "modal_seed_before": modal_seed(base),
            "modal_seed_after": modal_seed(scen),
            "exp_wins_before": base.wins_sum / base.n,
            "exp_wins_after": scen.wins_sum / scen.n,
        }
    )
    df["playoff_delta_pp"] = 100 * (df["playoff_after"] - df["playoff_before"])
    df["division_delta_pp"] = 100 * (df["division_after"] - df["division_before"])
    df["sb_delta_pp"] = 100 * (df["sb_after"] - df["sb_before"])
    df["impact"] = df["playoff_delta_pp"].abs() + df["division_delta_pp"].abs() + 3 * df["sb_delta_pp"].abs()
    return df.sort_values("impact", ascending=False).reset_index(drop=True)
