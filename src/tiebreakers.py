"""Official NFL tiebreaking procedures for division ranking and playoff seeding.

Implemented from the NFL Record & Fact Book / NFL.com "Tie-breaking procedures":

Division, two clubs                      Division, three or more clubs
 1 head-to-head                          1 head-to-head (record in games among the clubs)
 2 division record                       2 division record
 3 common games                          3 common games
 4 conference record                     4 conference record
 5 strength of victory                   5 strength of victory
 6 strength of schedule                  6 strength of schedule
 7 combined conference rank, points      7 combined conference rank, points
   scored and allowed                      scored and allowed
 8 combined rank among all teams         8 combined rank among all teams
 9 net points in common games            9 net points in common games
10 net points in all games              10 net points in all games
11 net touchdowns in all games          11 net touchdowns in all games
12 coin toss                            12 coin toss

Wild card, two clubs                     Wild card, three or more clubs
 1 head-to-head, if applicable           1 keep only the highest-ranked club of each division
 2 conference record                     2 head-to-head sweep (one club beat, or lost to,
 3 common games, minimum of four           each of the others)
 4 strength of victory                   3 conference record
 5 strength of schedule                  4 common games, minimum of four
 6 combined conference rank              5 strength of victory
 7 combined rank among all teams         6 strength of schedule
 8 net points in conference games        7 combined conference rank
 9 net points in all games               8 combined rank among all teams
10 net touchdowns                        9 net points in conference games
11 coin toss                            10 net points in all games
                                        11 net touchdowns
                                        12 coin toss

Whenever a step separates some clubs from the group, the clubs that remain tied
start over at step 1 (of the two-club procedure if two remain). Once one club is
selected, the others restart at step 1 for the next spot. Two clubs from the same
division in a wild-card tie are ordered by the division tiebreaker.

Unsupported: "net touchdowns" needs touchdown counts that the score model does not
simulate, so ties that survive net points go to the coin toss step (seeded RNG).
In practice ties essentially never reach these final steps.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .standings import N_TEAMS, BatchStandings, League


class LeagueStatic:
    """Per-batch constants shared by every TiebreakContext of the batch."""

    def __init__(self, league: League, gm: np.ndarray):
        self.league = league
        self.div = league.div.tolist()
        self.div_teams = [league.div_teams(d) for d in range(8)]
        self.conf_divs = [league.conf_divs(c) for c in range(2)]
        self.gm = gm.tolist()
        self.opps = [frozenset(np.nonzero(gm[t])[0].tolist()) for t in range(N_TEAMS)]


_LAZY = ("div_pct", "conf_pct", "sov", "sos", "conf_rank", "league_rank", "net_conf", "net_all", "hw", "ht", "pdm")


class TiebreakContext:
    """Plain-Python view of one simulated season, fast for repeated small lookups.

    Arrays are converted to Python lists only when a tiebreak step first reads them.
    """

    def __init__(self, league: League, st: BatchStandings, b: int, rng: np.random.Generator,
                 static: LeagueStatic | None = None):
        static = static or LeagueStatic(league, st.gm)
        self.league = league
        self.static = static
        self.div = static.div
        self.gm = static.gm
        self.opps = static.opps
        self._st = st
        self._b = b
        self.pct = st.pct[b].tolist()
        self.rng = rng
        self.div_rank: dict[int, int] = {}
        self.coin_tosses = 0
        self.trace: list[str] | None = None

    def __getattr__(self, name):
        if name in _LAZY:
            val = getattr(self._st, name)[self._b].tolist()
            setattr(self, name, val)
            return val
        raise AttributeError(name)

    def coin_toss(self, group: list[int]) -> int:
        self.coin_tosses += 1
        return group[int(self.rng.integers(len(group)))]


# ----------------------------------------------------------------------------- steps
# Each step returns the clubs that survive it (the best value), or None if the step
# does not apply. A step that keeps everyone is a no-op.

def _best(group, vals, higher=True):
    target = max(vals) if higher else min(vals)
    return [t for t, v in zip(group, vals) if v == target]


def _h2h(ctx: TiebreakContext, group):
    vals = []
    for t in group:
        w = ti = g = 0
        for o in group:
            if o != t:
                w += ctx.hw[t][o]
                ti += ctx.ht[t][o]
                g += ctx.gm[t][o]
        if g == 0:
            return None  # not every club played the others: not applicable
        vals.append((2 * w + ti) / (2 * g))
    return _best(group, vals)


def _sweep(ctx: TiebreakContext, group):
    for t in group:
        if all(ctx.gm[t][o] > 0 and ctx.hw[t][o] == ctx.gm[t][o] for o in group if o != t):
            return [t]
    for t in group:
        if all(ctx.gm[t][o] > 0 and ctx.hw[o][t] == ctx.gm[t][o] for o in group if o != t):
            return [o for o in group if o != t]
    return None


def _common_opps(ctx: TiebreakContext, group):
    common = frozenset.intersection(*(ctx.opps[t] for t in group))
    return common - set(group)


def _common(min_games: int):
    def step(ctx: TiebreakContext, group):
        opps = _common_opps(ctx, group)
        vals = []
        for t in group:
            w = ti = g = 0
            for o in opps:
                w += ctx.hw[t][o]
                ti += ctx.ht[t][o]
                g += ctx.gm[t][o]
            if g == 0 or g < min_games:
                return None
            vals.append((2 * w + ti) / (2 * g))
        return _best(group, vals)

    return step


def _net_common(ctx: TiebreakContext, group):
    opps = _common_opps(ctx, group)
    if not opps:
        return None
    return _best(group, [sum(ctx.pdm[t][o] for o in opps) for t in group])


def _attr(name: str, higher: bool = True):
    def step(ctx: TiebreakContext, group):
        arr = getattr(ctx, name)
        return _best(group, [arr[t] for t in group], higher)

    step.__name__ = name
    return step


DIVISION_STEPS: list[Callable] = [
    _h2h, _attr("div_pct"), _common(0), _attr("conf_pct"), _attr("sov"), _attr("sos"),
    _attr("conf_rank", higher=False), _attr("league_rank", higher=False), _net_common, _attr("net_all"),
]
WILDCARD_TWO_STEPS: list[Callable] = [
    _h2h, _attr("conf_pct"), _common(4), _attr("sov"), _attr("sos"),
    _attr("conf_rank", higher=False), _attr("league_rank", higher=False), _attr("net_conf"), _attr("net_all"),
]
WILDCARD_MULTI_STEPS: list[Callable] = [_sweep] + WILDCARD_TWO_STEPS[1:]

STEP_NAMES = {
    _h2h: "head-to-head", _sweep: "head-to-head sweep", _net_common: "net points in common games",
}


def _step_name(step) -> str:
    if step in STEP_NAMES:
        return STEP_NAMES[step]
    if step.__name__ == "step":
        return "common games"
    return step.__name__


# ----------------------------------------------------------------------------- procedures

def _top_per_division(ctx: TiebreakContext, group: list[int]) -> list[int]:
    best: dict[int, int] = {}
    for t in group:
        d = ctx.div[t]
        if d not in best or ctx.div_rank[t] < ctx.div_rank[best[d]]:
            best[d] = t
    return sorted(best.values())


def break_tie(ctx: TiebreakContext, group: list[int], kind: str) -> int:
    """Return the club that wins the tie among ``group`` (all with equal win %)."""
    group = sorted(group)
    while len(group) > 1:
        if kind == "wildcard":
            reduced = _top_per_division(ctx, group)
            if len(reduced) < len(group):
                if ctx.trace is not None:
                    ctx.trace.append(f"division tiebreaker: {group} -> {reduced}")
                group = reduced
                continue
            steps = WILDCARD_TWO_STEPS if len(group) == 2 else WILDCARD_MULTI_STEPS
        else:
            steps = DIVISION_STEPS
        for step in steps:
            surv = step(ctx, group)
            if surv is not None and 0 < len(surv) < len(group):
                if ctx.trace is not None:
                    ctx.trace.append(f"{_step_name(step)}: {group} -> {surv}")
                group = sorted(surv)
                break
        else:
            winner = ctx.coin_toss(group)
            if ctx.trace is not None:
                ctx.trace.append(f"coin toss: {group} -> {winner}")
            return winner
    return group[0]


def order_group(ctx: TiebreakContext, teams: list[int], kind: str) -> list[int]:
    """Order ``teams`` by win % and break every tie with the given procedure."""
    order: list[int] = []
    by_pct: dict[float, list[int]] = {}
    for t in teams:
        by_pct.setdefault(ctx.pct[t], []).append(t)
    for p in sorted(by_pct, reverse=True):
        tied = list(by_pct[p])
        while tied:
            pick = tied[0] if len(tied) == 1 else break_tie(ctx, tied, kind)
            order.append(pick)
            tied.remove(pick)
    return order


def rank_division(ctx: TiebreakContext, d: int) -> list[int]:
    pre = ctx.__dict__.get("pre_div_order")
    if pre is not None and pre[d] is not None:
        order = pre[d]  # no win-% ties in this division: plain sort (computed vectorized)
    else:
        order = order_group(ctx, ctx.static.div_teams[d], "division")
    for r, t in enumerate(order):
        ctx.div_rank[t] = r
    return order


def seed_conference(ctx: TiebreakContext, c: int) -> list[int]:
    """Seeds 1-7: division winners ranked 1-4, then the three best other clubs."""
    pools = {d: rank_division(ctx, d) for d in ctx.static.conf_divs[c]}
    winners = [pools[d][0] for d in pools]
    seeds = order_group(ctx, winners, "wildcard")
    rest = {d: list(order[1:]) for d, order in pools.items()}
    for _ in range(3):
        cands = [pool[0] for pool in rest.values() if pool]
        top = max(ctx.pct[t] for t in cands)
        tied = [t for t in cands if ctx.pct[t] == top]
        pick = tied[0] if len(tied) == 1 else break_tie(ctx, tied, "wildcard")
        seeds.append(pick)
        rest[ctx.div[pick]].pop(0)
    return seeds


def conference_order(ctx: TiebreakContext, c: int, n: int = 16) -> list[int]:
    """Full conference ranking (seeds, then the remaining clubs in wild-card order)."""
    seeds = seed_conference(ctx, c)
    pools = {d: [t for t in rank_division(ctx, d) if t not in seeds] for d in ctx.league.conf_divs(c)}
    order = list(seeds)
    while len(order) < n:
        cands = [pool[0] for pool in pools.values() if pool]
        if not cands:
            break
        top = max(ctx.pct[t] for t in cands)
        tied = [t for t in cands if ctx.pct[t] == top]
        pick = tied[0] if len(tied) == 1 else break_tie(ctx, tied, "wildcard")
        order.append(pick)
        pools[ctx.div[pick]].pop(0)
    return order


# ----------------------------------------------------------------------------- vectorized

def seed_batch(league: League, st: BatchStandings, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Seeds [B, 2, 7] for a batch.

    When no win-percentage ties touch a seeding decision the answer is a plain sort,
    computed vectorized. Every other (sim, conference) runs the full procedure above.
    Returns (seeds, slow_mask[B, 2]).
    """
    B = st.batch
    pct = st.pct
    seeds = np.empty((B, 2, 7), dtype=np.int64)
    slow = np.zeros((B, 2), dtype=bool)
    for c in (0, 1):
        divs = league.conf_divs(c)
        div_members = np.array([league.div_teams(d) for d in divs])  # [4, 4]
        dp = pct[:, div_members]  # [B, 4, 4]
        order = np.argsort(-dp, axis=2, kind="stable")
        sorted_p = np.take_along_axis(dp, order, axis=2)
        unique_top = sorted_p[:, :, 0] > sorted_p[:, :, 1]
        winners = div_members[np.arange(4)[None, :], order[:, :, 0]]  # [B, 4]
        wp = np.take_along_axis(pct, winners, axis=1)
        w_order = np.argsort(-wp, axis=1, kind="stable")
        wp_sorted = np.take_along_axis(wp, w_order, axis=1)
        winners_distinct = (np.diff(wp_sorted, axis=1) < 0).all(axis=1)
        conf_teams = np.where(league.conf == c)[0]
        is_winner = np.zeros((B, N_TEAMS), dtype=bool)
        np.put_along_axis(is_winner, winners, True, axis=1)
        others_p = np.where(is_winner[:, conf_teams], -1.0, pct[:, conf_teams])
        o_order = np.argsort(-others_p, axis=1, kind="stable")
        o_sorted = np.take_along_axis(others_p, o_order, axis=1)
        wc_distinct = (o_sorted[:, 0] > o_sorted[:, 1]) & (o_sorted[:, 1] > o_sorted[:, 2]) & (
            o_sorted[:, 2] > o_sorted[:, 3]
        )
        fast = unique_top.all(axis=1) & winners_distinct & wc_distinct
        seeds[:, c, :4] = np.take_along_axis(winners, w_order, axis=1)
        seeds[:, c, 4:] = conf_teams[o_order[:, :3]]
        slow[:, c] = ~fast
    static = LeagueStatic(league, st.gm)
    all_div = np.array(static.div_teams)  # [8, 4]
    dp = pct[:, all_div]
    d_order = np.argsort(-dp, axis=2, kind="stable")
    d_sorted = np.take_along_axis(dp, d_order, axis=2)
    d_clean = (np.diff(d_sorted, axis=2) < 0).all(axis=2)  # [B, 8] no ties inside the division
    d_teams = all_div[np.arange(8)[None, :, None], d_order]  # [B, 8, 4]
    for b in np.where(slow.any(axis=1))[0]:
        ctx = TiebreakContext(league, st, int(b), rng, static)
        clean, teams = d_clean[b].tolist(), d_teams[b].tolist()
        ctx.pre_div_order = [teams[d] if clean[d] else None for d in range(8)]
        for c in (0, 1):
            if slow[b, c]:
                seeds[b, c] = seed_conference(ctx, c)
    return seeds, slow
