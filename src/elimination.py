"""Exact playoff-elimination check.

A team is eliminated when NO combination of results in the remaining regular-season
games (wins, losses or ties) puts it in the playoffs, even if every tiebreaker goes
its way. For each team this is decided by two small 0/1 integer programs:

* Division path: can every division rival finish with a record no better than ours?
* Wild-card path: can we finish with at most two non-division-winners in our
  conference strictly ahead of us, for some choice of who wins each division?

The team is assumed to win all of its own remaining games, which is never worse
for it (its record is as good as possible and its opponents' as bad as possible).
Records are compared in half-wins (2 x wins + ties); every team plays 17 games, so
that is equivalent to comparing winning percentages.

Ties in the standings are resolved in the team's favour, so a team that can only be
shut out by tiebreakers is reported as alive. The result never marks a team that
can still get in as eliminated.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .standings import N_TEAMS, League, Schedule

BIG = 100.0  # larger than any possible gap in half-wins (2 x 17 games = 34)


def current_points(sched: Schedule) -> np.ndarray:
    """Half-wins (2 per win, 1 per tie) from completed games."""
    done = sched.completed
    h, a, hp, ap = sched.home[done], sched.away[done], sched.home_pts[done], sched.away_pts[done]
    pts = np.zeros(N_TEAMS)
    np.add.at(pts, h, np.where(hp > ap, 2, np.where(hp == ap, 1, 0)))
    np.add.at(pts, a, np.where(ap > hp, 2, np.where(hp == ap, 1, 0)))
    return pts


def _feasible(n_vars: int, rows: list[np.ndarray], lb: list[float], ub: list[float]) -> bool:
    if n_vars == 0:
        return all(lo <= 0 <= hi for lo, hi in zip(lb, ub))
    res = milp(c=np.zeros(n_vars), constraints=LinearConstraint(np.array(rows), lb, ub),
               integrality=np.ones(n_vars), bounds=Bounds(0, 1))
    # status 2 = proven infeasible; anything else (feasible, or a solver limit) counts as alive
    return res.status != 2


def can_make_playoffs(league: League, sched: Schedule, team: int, pts: np.ndarray | None = None) -> bool:
    pts = current_points(sched) if pts is None else pts
    conf = league.conf[team]
    in_conf = league.conf == conf
    rem = np.flatnonzero(~sched.completed)
    mine = (sched.home[rem] == team) | (sched.away[rem] == team)
    base = pts.astype(float).copy()
    base[team] += 2 * int(mine.sum())  # win out
    games = [g for g in rem[~mine] if in_conf[sched.home[g]] or in_conf[sched.away[g]]]
    n_g = len(games)

    def points(i: int, n_vars: int) -> np.ndarray:
        """Coefficients of team i's added half-wins over the game variables (home win, away win, tie)."""
        coef = np.zeros(n_vars)
        for k, g in enumerate(games):
            if sched.home[g] == i:
                coef[3 * k] += 2
                coef[3 * k + 2] += 1
            elif sched.away[g] == i:
                coef[3 * k + 1] += 2
                coef[3 * k + 2] += 1
        return coef

    def game_rows(n_vars):
        rows = []
        for k in range(n_g):
            r = np.zeros(n_vars)
            r[3 * k:3 * k + 3] = 1
            rows.append(r)
        return rows, [1.0] * n_g, [1.0] * n_g

    rivals = [i for i in range(N_TEAMS) if in_conf[i] and i != team]
    div_rivals = [i for i in rivals if league.div[i] == league.div[team]]

    # --- division path: every division rival finishes no better than us
    n = 3 * n_g
    rows, lb, ub = game_rows(n)
    for d in div_rivals:
        rows.append(points(d, n))
        lb.append(-np.inf)
        ub.append(base[team] - base[d])
    if _feasible(n, rows, lb, ub):
        return True

    # --- wild-card path: at most two non-division-winners strictly ahead of us
    n = 3 * n_g + 3 * len(rivals)
    col = {i: 3 * n_g + 3 * r for r, i in enumerate(rivals)}  # a_i (ahead), w_i (div winner), c_i (counts)
    rows, lb, ub = game_rows(n)
    coefs = {i: points(i, n) for i in rivals}
    for i in rivals:
        r = coefs[i].copy()  # P_i - P_t <= BIG * a_i
        r[col[i]] = -BIG
        rows.append(r)
        lb.append(-np.inf)
        ub.append(base[team] - base[i])
        r = np.zeros(n)  # c_i >= a_i - w_i
        r[col[i]], r[col[i] + 1], r[col[i] + 2] = 1, -1, -1
        rows.append(r)
        lb.append(-np.inf)
        ub.append(0.0)
    for d in league.conf_divs(conf):
        members = [i for i in rivals if league.div[i] == d]
        r = np.zeros(n)  # exactly one division winner (never us on this path)
        for i in members:
            r[col[i] + 1] = 1
        rows.append(r)
        lb.append(1.0)
        ub.append(1.0)
        for i in members:  # the winner is at least as good as everyone else in its division
            for j in members:
                if i != j:
                    r = coefs[j] - coefs[i]
                    r[col[i] + 1] += BIG
                    rows.append(r)
                    lb.append(-np.inf)
                    ub.append(base[i] - base[j] + BIG)
    r = np.zeros(n)  # at most two non-division-winners ahead of us
    for i in rivals:
        r[col[i] + 2] = 1
    rows.append(r)
    lb.append(-np.inf)
    ub.append(2.0)
    return _feasible(n, rows, lb, ub)


def playoff_eliminated(league: League, sched: Schedule) -> np.ndarray:
    """Boolean [32]: teams with no possible path into the playoffs."""
    pts = current_points(sched)
    return np.array([not can_make_playoffs(league, sched, t, pts) for t in range(N_TEAMS)])
