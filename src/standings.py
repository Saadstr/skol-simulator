"""League structure, schedules and vectorized standings for batches of simulated seasons."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

N_TEAMS = 32


@dataclass(frozen=True)
class League:
    teams: tuple[str, ...]
    conf: np.ndarray  # 0 = AFC, 1 = NFC
    div: np.ndarray  # 0..7, conference-major (AFC East .. NFC West)
    div_names: tuple[str, ...]
    names: tuple[str, ...]

    @classmethod
    def from_teams(cls, teams: pd.DataFrame) -> "League":
        t = teams.sort_values("team_abbr").reset_index(drop=True)
        div_names = tuple(sorted(t["team_division"].unique()))
        if len(t) != N_TEAMS or len(div_names) != 8:
            raise ValueError(f"Expected 32 teams in 8 divisions, got {len(t)} / {len(div_names)}")
        div = t["team_division"].map({d: i for i, d in enumerate(div_names)}).to_numpy()
        conf = (div >= 4).astype(int)
        names = tuple(t["team_name"]) if "team_name" in t else tuple(t["team_abbr"])
        return cls(tuple(t["team_abbr"]), conf, div, div_names, names)

    @property
    def index(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.teams)}

    def conf_divs(self, c: int) -> list[int]:
        return [d for d in range(8) if d // 4 == c]

    def div_teams(self, d: int) -> list[int]:
        return [i for i in range(N_TEAMS) if self.div[i] == d]


@dataclass
class Schedule:
    """Regular-season games of one season as integer arrays."""

    game_id: np.ndarray
    week: np.ndarray
    home: np.ndarray
    away: np.ndarray
    completed: np.ndarray
    home_pts: np.ndarray  # -1 where not completed
    away_pts: np.ndarray
    div_game: np.ndarray
    conf_game: np.ndarray
    gm: np.ndarray  # [32, 32] number of games between each pair

    @property
    def n_games(self) -> int:
        return len(self.home)

    @classmethod
    def from_frame(cls, league: League, games: pd.DataFrame) -> "Schedule":
        g = games[games["game_type"] == "REG"].reset_index(drop=True)
        idx = league.index
        home = g["home_team"].map(idx).to_numpy()
        away = g["away_team"].map(idx).to_numpy()
        if np.isnan(home.astype(float)).any() or np.isnan(away.astype(float)).any():
            raise ValueError("Schedule contains teams that are not in the league")
        home, away = home.astype(np.int64), away.astype(np.int64)
        done = (g["home_score"].notna() & g["away_score"].notna()).to_numpy()
        hp = g["home_score"].fillna(-1).to_numpy(np.int64)
        ap = g["away_score"].fillna(-1).to_numpy(np.int64)
        gm = np.zeros((N_TEAMS, N_TEAMS), dtype=np.int64)
        np.add.at(gm, (home, away), 1)
        np.add.at(gm, (away, home), 1)
        return cls(
            game_id=g["game_id"].to_numpy(),
            week=g["week"].to_numpy(),
            home=home,
            away=away,
            completed=done,
            home_pts=hp,
            away_pts=ap,
            div_game=league.div[home] == league.div[away],
            conf_game=league.conf[home] == league.conf[away],
            gm=gm,
        )


@dataclass
class BatchStandings:
    W: np.ndarray
    L: np.ndarray
    T: np.ndarray
    pct: np.ndarray
    div_pct: np.ndarray
    conf_pct: np.ndarray
    hw: np.ndarray  # [B, 32, 32] wins of row team over column team
    ht: np.ndarray  # [B, 32, 32] ties between row and column team
    pdm: np.ndarray  # [B, 32, 32] net points of row team against column team
    sov: np.ndarray
    sos: np.ndarray
    conf_rank: np.ndarray  # combined rank (points scored + points allowed) within conference, lower is better
    league_rank: np.ndarray
    net_conf: np.ndarray
    net_all: np.ndarray
    pf: np.ndarray
    pa: np.ndarray
    gm: np.ndarray

    @property
    def batch(self) -> int:
        return self.W.shape[0]


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    # values are compared for exact equality by the tiebreakers; num/den of integers is
    # correctly rounded, so equal fractions always produce identical floats
    out = np.zeros(num.shape, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _team_sum(B: int, idx: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Sum ``weights`` [B, G] into [B, 32] by team index ``idx`` [G]."""
    flat = (np.arange(B)[:, None] * N_TEAMS + idx[None, :]).ravel()
    return np.bincount(flat, weights=weights.ravel(), minlength=B * N_TEAMS).reshape(B, N_TEAMS)


def _pair_sum(B: int, a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> np.ndarray:
    flat = (np.arange(B)[:, None] * (N_TEAMS * N_TEAMS) + (a * N_TEAMS + b)[None, :]).ravel()
    out = np.bincount(flat, weights=weights.ravel(), minlength=B * N_TEAMS * N_TEAMS)
    return out.reshape(B, N_TEAMS, N_TEAMS)


def compute_standings(league: League, sched: Schedule, hp: np.ndarray, ap: np.ndarray,
                      played: np.ndarray | None = None) -> BatchStandings:
    """Standings and every tiebreaker input for a batch of seasons.

    ``hp``/``ap`` are [B, G] home/away points. ``played`` optionally masks games that
    have not been played (used only for partial, real-world standings).
    """
    hp = np.asarray(hp, dtype=np.int64)
    ap = np.asarray(ap, dtype=np.int64)
    B = hp.shape[0]
    if played is None:
        played = np.ones(sched.n_games, dtype=bool)
    pl = np.broadcast_to(played[None, :].astype(np.float64), hp.shape)
    hw = (hp > ap) * pl
    aw = (ap > hp) * pl
    tie = (hp == ap) * pl
    h, a = sched.home, sched.away

    W = _team_sum(B, h, hw) + _team_sum(B, a, aw)
    L = _team_sum(B, h, aw) + _team_sum(B, a, hw)
    T = _team_sum(B, h, tie) + _team_sum(B, a, tie)
    G = W + L + T

    def masked(mask):
        m = mask[None, :]
        w = _team_sum(B, h, hw * m) + _team_sum(B, a, aw * m)
        t = _team_sum(B, h, tie * m) + _team_sum(B, a, tie * m)
        g = _team_sum(B, h, pl * m) + _team_sum(B, a, pl * m)
        return _ratio(2 * w + t, 2 * g)

    div_pct = masked(sched.div_game.astype(float))
    conf_pct = masked(sched.conf_game.astype(float))

    hw_m = _pair_sum(B, h, a, hw) + _pair_sum(B, a, h, aw)
    ht_m = _pair_sum(B, h, a, tie) + _pair_sum(B, a, h, tie)
    diff = (hp - ap) * pl
    pdm = _pair_sum(B, h, a, diff) + _pair_sum(B, a, h, -diff)

    pf = _team_sum(B, h, hp * pl) + _team_sum(B, a, ap * pl)
    pa = _team_sum(B, h, ap * pl) + _team_sum(B, a, hp * pl)
    cm = sched.conf_game[None, :].astype(float)
    net_conf = _team_sum(B, h, diff * cm) + _team_sum(B, a, -diff * cm)

    gm_played = np.zeros((N_TEAMS, N_TEAMS))
    np.add.at(gm_played, (h[played], a[played]), 1)
    np.add.at(gm_played, (a[played], h[played]), 1)

    two_wt = 2 * W + T
    sos = _ratio(two_wt @ gm_played.T, (2 * G) @ gm_played.T)
    sov = _ratio(np.einsum("bto,bo->bt", hw_m, two_wt), np.einsum("bto,bo->bt", hw_m, 2 * G))

    same_conf = league.conf[:, None] == league.conf[None, :]
    pf_better = pf[:, None, :] > pf[:, :, None]  # [b, t, o]: o scored more than t
    pa_better = pa[:, None, :] < pa[:, :, None]
    conf_rank = 2 + (pf_better & same_conf).sum(-1) + (pa_better & same_conf).sum(-1)
    league_rank = 2 + pf_better.sum(-1) + pa_better.sum(-1)

    return BatchStandings(
        W=W.astype(np.int64), L=L.astype(np.int64), T=T.astype(np.int64), pct=_ratio(two_wt, 2 * G),
        div_pct=div_pct, conf_pct=conf_pct,
        hw=hw_m.astype(np.int16), ht=ht_m.astype(np.int16), pdm=pdm.astype(np.int32),
        sov=sov, sos=sos, conf_rank=conf_rank, league_rank=league_rank,
        net_conf=net_conf.astype(np.int64), net_all=(pf - pa).astype(np.int64),
        pf=pf.astype(np.int64), pa=pa.astype(np.int64), gm=gm_played.astype(np.int64),
    )


def proven_eliminated(league: League, sched: Schedule) -> np.ndarray:
    """Teams that cannot reach the playoffs under ANY outcome of the remaining games.

    Sufficient (conservative) test. Let A be the conference rivals whose worst-case
    winning percentage is strictly above team t's best case. Team t is out when
      * some member of A is in t's division (t cannot win the division), and
      * at least three members of A are guaranteed NOT to be division winners. Each
        division crowns one winner, so at least |A| - (number of divisions in A) of
        them are wild-card contenders that finish ahead of t.
    Ties that would go to tiebreakers are never treated as decided, so a team that
    is only eliminated through tiebreakers is reported as alive.
    """
    done = sched.completed
    h, a = sched.home, sched.away
    hp, ap = sched.home_pts, sched.away_pts
    w = np.zeros(N_TEAMS)
    t = np.zeros(N_TEAMS)
    np.add.at(w, h[done & (hp > ap)], 1)
    np.add.at(w, a[done & (ap > hp)], 1)
    np.add.at(t, h[done & (hp == ap)], 1)
    np.add.at(t, a[done & (hp == ap)], 1)
    total = np.zeros(N_TEAMS)
    np.add.at(total, h, 1)
    np.add.at(total, a, 1)
    rem = np.zeros(N_TEAMS)
    np.add.at(rem, h[~done], 1)
    np.add.at(rem, a[~done], 1)
    best = (w + rem + 0.5 * t) / total
    worst = (w + 0.5 * t) / total
    out = np.zeros(N_TEAMS, dtype=bool)
    for i in range(N_TEAMS):
        rivals = (league.conf == league.conf[i]) & (np.arange(N_TEAMS) != i)
        ahead = rivals & (worst > best[i])
        blocked_division = (ahead & (league.div == league.div[i])).any()
        non_winners = int(ahead.sum()) - len(set(league.div[ahead].tolist()))
        if blocked_division and non_winners >= 3:
            out[i] = True
    return out
