"""Standings math and the official tiebreaking procedures (synthetic test leagues)."""
import numpy as np
import pytest

from helpers import context_from_games, full_schedule, make_league, sim_inputs
from src.simulation import simulate_batch
from src.standings import Schedule, compute_standings
from src.tiebreakers import TiebreakContext, break_tie, order_group, rank_division, seed_batch, seed_conference

L = make_league()


def test_schedule_is_valid():
    s = Schedule.from_frame(L, full_schedule(L))
    assert s.n_games == 272
    per_team = np.bincount(np.concatenate([s.home, s.away]), minlength=32)
    assert (per_team == 17).all()
    assert (s.gm == s.gm.T).all()


def test_standings_counts_and_ties():
    # T00 beats T01, ties T02; T01 beats T04 (other division, same conference); T00 loses to T16 (NFC)
    ctx_games = [(0, 1, 24, 10), (2, 0, 17, 17), (1, 4, 20, 3), (16, 0, 31, 7)]
    ctx = context_from_games(L, ctx_games)
    st = ctx._st
    assert (st.W[0, [0, 1, 2]] == [1, 1, 0]).all()
    assert (st.L[0, [0, 1, 2]] == [1, 1, 0]).all()
    assert (st.T[0, [0, 2]] == [1, 1]).all()
    assert st.pct[0, 0] == pytest.approx(1.5 / 3)
    assert st.div_pct[0, 0] == pytest.approx(0.75)  # 1-0-1 in division
    assert st.conf_pct[0, 0] == pytest.approx(0.75)
    assert st.hw[0, 0, 1] == 1 and st.ht[0, 0, 2] == 1 and st.ht[0, 2, 0] == 1
    assert st.pdm[0, 0, 1] == 14 and st.pdm[0, 1, 0] == -14
    assert st.net_all[0, 0] == 14 + 0 - 24
    # strength of victory of T00 = record of T01 (1-1) ; strength of schedule = T01 + T02 + T16
    assert st.sov[0, 0] == pytest.approx(0.5)
    assert st.sos[0, 0] == pytest.approx((1 + 0.5 + 1) / (2 + 1 + 1))
    assert ctx.pct[0] == pytest.approx(st.pct[0, 0])


def test_division_two_club_head_to_head():
    # T00 and T01 both 1-1; T00 beat T01
    ctx = context_from_games(L, [(0, 1, 20, 10), (2, 0, 30, 3), (1, 3, 14, 7)])
    assert break_tie(ctx, [0, 1], "division") == 0


def test_division_two_club_division_record_after_split():
    # split head-to-head; T01 has the better division record
    g = [(0, 1, 20, 10), (1, 0, 20, 10), (2, 0, 30, 3), (1, 3, 14, 7), (0, 16, 21, 0), (17, 1, 21, 0)]
    ctx = context_from_games(L, g)
    assert ctx.pct[0] == ctx.pct[1]
    assert break_tie(ctx, [0, 1], "division") == 1


def test_division_three_club_head_to_head_then_two_club_restart():
    # T00, T01, T02 all 3-2: T00 beat T01 twice, T01 beat T02 twice, T02 beat T00 once
    g = [(0, 1, 20, 10), (1, 0, 10, 20), (1, 2, 20, 10), (2, 1, 10, 20), (2, 0, 20, 10),
         (3, 2, 10, 20), (3, 1, 10, 20), (0, 3, 10, 20), (2, 17, 20, 10), (16, 0, 10, 20)]
    ctx = context_from_games(L, g)
    assert ctx.pct[0] == ctx.pct[1] == ctx.pct[2]
    # among the three: T00 2-1, T01 2-2, T02 1-2 -> T00 wins the division
    order = order_group(ctx, [0, 1, 2], "division")
    assert order[0] == 0
    # T01 vs T02 restart at two-club head-to-head: T01 swept T02
    assert order[1:] == [1, 2]


def test_wildcard_three_club_sweep_beats_conference_record():
    X, Y, Z = 0, 4, 8  # different AFC divisions
    F = [12, 13, 1, 2, 5, 6]  # AFC fillers
    N = [16, 17, 18]
    g = [(X, Y, 20, 10), (X, Z, 20, 10), (F[0], X, 20, 10), (F[1], X, 20, 10),  # X 2-2, conf 2-2
         (Y, F[2], 20, 10), (Y, F[3], 20, 10), (N[0], Y, 20, 10),  # Y 2-2, conf 2-1
         (Z, F[4], 20, 10), (Z, F[5], 20, 10), (N[1], Z, 20, 10)]  # Z 2-2, conf 2-1
    ctx = context_from_games(L, g)
    assert ctx.pct[X] == ctx.pct[Y] == ctx.pct[Z]
    assert ctx.conf_pct[X] < ctx.conf_pct[Y]
    assert break_tie(ctx, [X, Y, Z], "wildcard") == X


def test_wildcard_restart_to_two_club_head_to_head():
    X, Y, Z = 0, 4, 8
    F1, F2, F3, F4, F5 = 12, 13, 14, 1, 2
    N1, N2, N3, N4, N5, N6 = 16, 17, 18, 19, 20, 21
    g = [(X, Y, 20, 10), (F1, X, 20, 10), (X, N1, 20, 10),  # X 2-1, conf 1-1
         (Y, F2, 20, 10), (Y, N2, 20, 10),  # Y 2-1, conf 1-1
         (F3, Z, 20, 10), (Z, N3, 20, 10), (Z, N4, 20, 10),  # Z 2-1, conf 0-1
         (F2, F4, 20, 10), (F2, F5, 20, 10), (N2, N5, 20, 10), (N2, N6, 20, 10)]  # Y's victims are strong
    ctx = context_from_games(L, g)
    assert ctx.pct[X] == ctx.pct[Y] == ctx.pct[Z]
    assert ctx.sov[Y] > ctx.sov[X]  # without the restart, strength of victory would pick Y
    assert break_tie(ctx, [X, Y, Z], "wildcard") == X


def test_wildcard_same_division_uses_division_order():
    # T00 and T01 (same division) tie T04 (other division); only the higher-ranked of T00/T01 may advance
    g = [(0, 1, 20, 10), (1, 0, 10, 20), (4, 16, 20, 10), (17, 4, 20, 10), (0, 18, 10, 20), (1, 19, 20, 10)]
    ctx = context_from_games(L, g)
    rank_division(ctx, 0)
    assert ctx.div_rank[0] < ctx.div_rank[1]
    winner = break_tie(ctx, [0, 1, 4], "wildcard")
    assert winner in (0, 4)


def test_coin_toss_is_reproducible():
    a = context_from_games(L, [], seed=7)
    b = context_from_games(L, [], seed=7)
    assert break_tie(a, [0, 4, 8], "wildcard") == break_tie(b, [0, 4, 8], "wildcard")
    assert a.coin_tosses == 1


def test_fast_path_matches_full_procedure():
    s = Schedule.from_frame(L, full_schedule(L))
    strength = np.random.default_rng(3).normal(0, 0.8, 32)
    inp = sim_inputs(L, s, strength=strength, p_tie=0.01)
    br = simulate_batch(inp, 400, np.random.default_rng(11))
    st = br.standings
    seeds, slow = seed_batch(L, st, np.random.default_rng(0))
    checked = 0
    for b in range(st.batch):
        ctx = TiebreakContext(L, st, b, np.random.default_rng(0))
        for c in (0, 1):
            full = seed_conference(ctx, c)
            if ctx.coin_tosses == 0:
                assert list(seeds[b, c]) == full, (b, c)
                checked += 1
    assert checked > 700
    assert slow.mean() > 0  # the full procedure is exercised


def test_division_winner_is_best_in_division():
    s = Schedule.from_frame(L, full_schedule(L))
    inp = sim_inputs(L, s, p_home=0.55)
    br = simulate_batch(inp, 300, np.random.default_rng(5))
    pct = br.standings.pct
    for b in range(300):
        for c in (0, 1):
            winners = br.playoffs.seeds[b, c, :4]
            assert len({L.div[w] for w in winners}) == 4
            for w in winners:
                rivals = L.div_teams(L.div[w])
                assert pct[b, w] == pct[b, rivals].max()
            # seeds 1-4 sorted by record, wild cards sorted by record
            assert (np.diff(pct[b, winners]) <= 0).all()
            assert (np.diff(pct[b, br.playoffs.seeds[b, c, 4:]]) <= 0).all()
            # every wild card is at least as good as every non-qualifier that is not a division winner
            conf = np.flatnonzero(L.conf == c)
            out = [t for t in conf if t not in br.playoffs.seeds[b, c]]
            assert pct[b, br.playoffs.seeds[b, c, 6]] >= pct[b, out].max()
