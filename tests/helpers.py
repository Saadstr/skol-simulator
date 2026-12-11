"""Synthetic (test-only) leagues and schedules. Nothing here is real NFL data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulation import SimInputs
from src.models import ScoreModel
from src.standings import League, Schedule, compute_standings
from src.tiebreakers import TiebreakContext

DIV_NAMES = ["AFC East", "AFC North", "AFC South", "AFC West", "NFC East", "NFC North", "NFC South", "NFC West"]


def make_league() -> League:
    teams = pd.DataFrame(
        {
            "team_abbr": [f"T{i:02d}" for i in range(32)],
            "team_name": [f"Test Team {i:02d}" for i in range(32)],
            "team_division": [DIV_NAMES[i // 4] for i in range(32)],
        }
    )
    return League.from_teams(teams)


def full_schedule(league: League) -> pd.DataFrame:
    """A valid 17-game, 272-game schedule with the NFL's rotation structure."""
    t = league.teams
    games = []

    def add(h, a):
        games.append((t[h], t[a]))

    for d in range(8):
        m = [d * 4 + i for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                add(m[i], m[j])
                add(m[j], m[i])
    for c in (0, 1):
        base = 4 * c
        for d in (base, base + 2):  # intra-conference division pairing: 0-1, 2-3
            e = d + 1
            for i in range(4):
                for j in range(4):
                    (add if (i + j) % 2 == 0 else (lambda h, a: add(a, h)))(d * 4 + i, e * 4 + j)
        for d, e in ((base, base + 2), (base, base + 3), (base + 1, base + 2), (base + 1, base + 3)):
            for i in range(4):
                add(d * 4 + i, e * 4 + i)
    for d in range(4):  # inter-conference: d vs d+4, all 16 pairs
        for i in range(4):
            for j in range(4):
                (add if (i + j) % 2 == 0 else (lambda h, a: add(a, h)))(d * 4 + i, (d + 4) * 4 + j)
    for d in range(4):  # 17th game: same place in another inter-conference division
        e = (d + 1) % 4 + 4
        for i in range(4):
            add(d * 4 + i, e * 4 + i)
    df = pd.DataFrame(games, columns=["home_team", "away_team"])
    df["game_type"] = "REG"
    df["game_id"] = [f"test_{k:03d}" for k in range(len(df))]
    df["week"] = np.arange(len(df)) % 18 + 1
    df["home_score"] = np.nan
    df["away_score"] = np.nan
    return df


def sim_inputs(league: League, sched: Schedule, p_home: float | np.ndarray = 0.5, p_tie: float = 0.0,
               strength: np.ndarray | None = None) -> SimInputs:
    G = sched.n_games
    p = np.broadcast_to(np.asarray(p_home, dtype=float), (G,)).copy()
    if strength is not None:
        p = 1 / (1 + np.exp(-(strength[sched.home] - strength[sched.away])))
        P = 1 / (1 + np.exp(-(strength[:, None] - strength[None, :])))
    else:
        P = np.full((32, 32), 0.5)
    return SimInputs(
        league=league, sched=sched, p_home=p, p_tie=np.full(G, p_tie), p_home_site=P, p_neutral=P,
        score=ScoreModel(margin_sd=13.0, total_mean=45.0, total_sd=13.0), model_name="test",
    )


def context_from_games(league: League, games: list[tuple[int, int, int, int]], seed: int = 0) -> TiebreakContext:
    """Tiebreak context for one season given (home, away, home_pts, away_pts) tuples."""
    df = pd.DataFrame(
        {
            "home_team": [league.teams[h] for h, _, _, _ in games],
            "away_team": [league.teams[a] for _, a, _, _ in games],
            "home_score": [hp for *_, hp, _ in games],
            "away_score": [ap for *_, ap in games],
        }
    )
    df["game_type"] = "REG"
    df["game_id"] = [f"g{i}" for i in range(len(df))]
    df["week"] = 1
    s = Schedule.from_frame(league, df)
    st = compute_standings(league, s, s.home_pts[None, :], s.away_pts[None, :])
    return TiebreakContext(league, st, 0, np.random.default_rng(seed))
