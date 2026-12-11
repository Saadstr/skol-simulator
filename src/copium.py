"""Vikings Copium Mode.

Entertainment layer on top of the unmodified simulator. It never changes a
probability: it simply keeps drawing independent seasons from the selected model
until Minnesota (or any chosen team) wins the Super Bowl.

Searching until success is a *conditional selection* process. The number of
seasons needed is a geometric random variable with mean 1/p; finding a title says
nothing new about p. Unfortunately.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FRANCHISE_FIRST_SEASON, FRANCHISE_INACTIVE, SUPER_BOWL_CHAMPIONS_BEFORE_DATA, VIKINGS
from .simulation import SimInputs, batch_plan, extract_season, simulate_batch

LOADING_MESSAGES = [
    "Searching the multiverse for a competent fourth quarter...",
    "Simulating another generation of Minnesota sports fans...",
    "Accounting for historical emotional damage...",
    "Checking whether the kicker made it this time...",
    "Attempting to overcome decades of organizational trauma...",
    "Statistically significant disappointment detected.",
    "Increasing sample size. Not expectations.",
    "Running advanced copium algorithms...",
    "Searching for a timeline where everything goes right...",
    "The probability model has requested emotional support.",
    "This is why we can't have nice things.",
]

COPIUM_LEVELS = [
    (25, "This might actually be our year."),
    (50, "Cautiously delusional."),
    (75, "The annual tradition continues."),
    (90, "Advanced statistical denial."),
    (100.0001, "Certified Minnesota sports fan."),
]

REALITY_CHECK = (
    "Finding a simulated Vikings championship does not increase the probability of one "
    "occurring in real life. Unfortunately."
)


@dataclass
class CopiumResult:
    found: bool
    sims_run: int  # seasons examined up to and including the first title
    failures: int  # seasons without a title before it (the Emotional Damage Counter)
    season: dict | None
    max_sims: int


def copium_index(sb_prob: float) -> tuple[float, str]:
    """Entertainment-only: 100 minus the Super Bowl win probability in percent."""
    idx = 100.0 - 100.0 * sb_prob
    for upper, text in COPIUM_LEVELS:
        if idx < upper:
            return idx, text
    return idx, COPIUM_LEVELS[-1][1]


def simulate_until(inputs: SimInputs, team: int, max_sims: int, seed: int | None = None,
                   batch_size: int = 2_000, on_batch=None) -> CopiumResult:
    """Draw seasons in batches until ``team`` wins the Super Bowl or ``max_sims`` is reached.

    Seasons are examined in order; the first title in the first batch that has one is
    the result, and later seasons of that batch are discarded, so the reported count
    is exactly the position of the first success. ``on_batch(done)`` is called after
    each unsuccessful batch and may return False to stop early.
    """
    sizes = batch_plan(max_sims, batch_size)
    children = np.random.SeedSequence(seed).spawn(len(sizes))
    done = 0
    for size, child in zip(sizes, children):
        br = simulate_batch(inputs, size, np.random.default_rng(child))
        hits = np.flatnonzero(br.playoffs.champion == team)
        if hits.size:
            i = int(hits[0])
            return CopiumResult(True, done + i + 1, done + i, extract_season(inputs, br, i), max_sims)
        done += size
        if on_batch is not None and on_batch(done) is False:
            break
    return CopiumResult(False, done, done, None, max_sims)


def drought(schedules: pd.DataFrame, current_season: int, team: str = VIKINGS) -> dict:
    """Completed seasons without a Super Bowl title: since the team's last title, or, with
    none, since the franchise began (Minnesota: 1961). Seasons the franchise did not play
    are skipped."""
    sb = schedules[(schedules["game_type"] == "SB") & schedules["home_score"].notna()]
    last_complete = int(sb["season"].max()) if len(sb) else current_season - 1
    winners = np.where(sb["home_score"] > sb["away_score"], sb["home_team"], sb["away_team"])
    early = [s for s, t in SUPER_BOWL_CHAMPIONS_BEFORE_DATA.items() if t == team]
    titles = sorted(set(early + sb.loc[winners == team, "season"].astype(int).tolist()))
    start = (titles[-1] + 1) if titles else FRANCHISE_FIRST_SEASON[team]
    skipped = sum(1 for s in FRANCHISE_INACTIVE.get(team, ()) if start <= s <= last_complete)
    return {
        "seasons": max(0, last_complete - start + 1 - skipped),
        "since": start,
        "last_complete": last_complete,
        "titles": titles,
        "ever_won": bool(titles),
    }


def journey(inputs: SimInputs, reg_games: pd.DataFrame, season: dict, team: int) -> dict:
    """Regular-season results and the playoff path of ``team`` in one simulated season."""
    league = inputs.league
    s = inputs.sched
    rows = []
    for g in np.flatnonzero((s.home == team) | (s.away == team)):
        home = s.home[g] == team
        opp = s.away[g] if home else s.home[g]
        pf = int(season["hp"][g] if home else season["ap"][g])
        pa = int(season["ap"][g] if home else season["hp"][g])
        rows.append({
            "Week": int(s.week[g]),
            "Opponent": ("vs " if home else "@ ") + league.teams[opp],
            "Result": "W" if pf > pa else ("L" if pf < pa else "T"),
            "Score": f"{pf}-{pa}",
            "Real game": "Played" if s.completed[g] else "Simulated",
        })
    reg = pd.DataFrame(rows).sort_values("Week")
    c = int(league.conf[team])
    seeds = list(season["seeds"][c])
    seed = seeds.index(team) + 1 if team in seeds else None
    path = []
    rounds = [("Wild Card", season["wc_games"][c], season["wc_win"][c]),
              ("Divisional", season["div_games"][c], season["div_win"][c]),
              ("Conference Championship", season["conf_games"][c][None, :], season["conf_win"][c:c + 1])]
    for name, games, winners in rounds:
        for (h, a), w in zip(np.asarray(games).reshape(-1, 2), np.asarray(winners).ravel()):
            if team in (h, a):
                opp = a if h == team else h
                path.append({"Round": name, "Opponent": league.teams[opp],
                             "Opponent seed": seeds.index(opp) + 1, "Site": "Home" if h == team else "Away",
                             "Result": "Won" if w == team else "Lost"})
    sb_opp = None
    if seed is not None and season["conf_win"][c] == team:
        sb_opp = int(season["conf_win"][1 - c])
        path.append({"Round": "Super Bowl", "Opponent": league.teams[sb_opp],
                     "Opponent seed": list(season["seeds"][1 - c]).index(sb_opp) + 1, "Site": "Neutral",
                     "Result": "Won" if season["champion"] == team else "Lost"})
    return {
        "regular_season": reg,
        "record": (int(season["W"][team]), int(season["L"][team]), int(season["T"][team])),
        "seed": seed,
        "playoffs": pd.DataFrame(path),
        "sb_opponent": league.teams[sb_opp] if sb_opp is not None else None,
    }
