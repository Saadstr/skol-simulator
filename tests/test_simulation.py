"""Simulation invariants, playoffs, forced outcomes, ties, reproducibility, Cope Mode."""
import numpy as np
import pandas as pd
import pytest

from helpers import full_schedule, make_league, sim_inputs
from src.cope import cope_index, drought, simulate_until
from src.playoffs import no_forced, simulate_playoffs
from src.scenarios import clean_forced, compare
from src.simulation import forced_array, run_simulation, simulate_batch
from src.standings import Schedule, proven_eliminated

L = make_league()


@pytest.fixture(scope="module")
def sched():
    return Schedule.from_frame(L, full_schedule(L))


@pytest.fixture(scope="module")
def inputs(sched):
    strength = np.random.default_rng(1).normal(0, 0.7, 32)
    return sim_inputs(L, sched, strength=strength, p_tie=0.004)


@pytest.fixture(scope="module")
def summary(inputs):
    return run_simulation(inputs, 4000, seed=42, batch_size=1000, workers=1)


def test_invariants_per_simulation(inputs):
    br = simulate_batch(inputs, 2000, np.random.default_rng(0))
    po = br.playoffs
    mr = po.max_round()
    assert ((mr >= 1).sum(axis=1) == 14).all()  # 14 playoff teams
    assert (po.seeds[:, :, :4].reshape(2000, -1).shape[1] == 8)
    for b in range(0, 2000, 97):
        assert len(set(po.seeds[b].ravel())) == 14
        winners = po.seeds[b, :, :4].ravel()
        assert sorted(L.div[winners]) == list(range(8))  # exactly one winner per division
    assert ((mr == 5).sum(axis=1) == 1).all()  # one champion
    assert ((mr >= 4).sum(axis=1) == 2).all()  # two Super Bowl teams
    assert ((mr >= 2).sum(axis=1) == 8).all()  # eight divisional-round teams
    assert ((mr >= 3).sum(axis=1) == 4).all()
    for c in (0, 1):
        conf = L.conf[po.sb_teams[:, c]]
        assert (conf == c).all()


def test_summary_probabilities(summary):
    reach = summary.reach
    assert reach[:, 5].sum() == pytest.approx(1.0)
    assert reach[:, 4].sum() == pytest.approx(2.0)
    assert reach[:, 1].sum() == pytest.approx(14.0)
    assert (summary.seed_counts[:, 1:5].sum() / summary.n) == pytest.approx(8.0)
    assert ((reach >= 0) & (reach <= 1)).all()
    assert summary.seed_counts.sum(axis=1).tolist() == [summary.n] * 32
    exp_games = (summary.wins_sum + summary.losses_sum + summary.ties_sum) / summary.n
    assert np.allclose(exp_games, 17)
    se = summary.se(reach[:, 5])
    assert (se >= 0).all() and se.max() < 0.01


def test_reproducible_and_worker_independent(inputs):
    a = run_simulation(inputs, 3000, seed=9, batch_size=1000, workers=1)
    b = run_simulation(inputs, 3000, seed=9, batch_size=1000, workers=1)
    c = run_simulation(inputs, 3000, seed=9, batch_size=1000, workers=2)
    d = run_simulation(inputs, 3000, seed=10, batch_size=1000, workers=1)
    assert (a.round_counts == b.round_counts).all() and (a.record_counts == b.record_counts).all()
    assert (a.round_counts == c.round_counts).all() and a.bracket_counts == c.bracket_counts
    assert not (a.round_counts == d.round_counts).all()


def test_forced_outcomes_respected_everywhere(inputs, sched):
    gids = sched.game_id
    forced = {gids[0]: "home", gids[1]: "away", gids[2]: "tie"}
    codes = forced_array(sched, forced)
    br = simulate_batch(inputs, 1500, np.random.default_rng(3), codes)
    assert (br.hp[:, 0] > br.ap[:, 0]).all()
    assert (br.hp[:, 1] < br.ap[:, 1]).all()
    assert (br.hp[:, 2] == br.ap[:, 2]).all()
    assert (br.hp >= 0).all() and (br.ap >= 0).all()


def test_forced_rejects_played_games():
    df = full_schedule(L)
    df.loc[0, ["home_score", "away_score"]] = [21, 14]
    s = Schedule.from_frame(L, df)
    with pytest.raises(ValueError):
        forced_array(s, {s.game_id[0]: "home"})
    with pytest.raises(ValueError):
        clean_forced(s, {s.game_id[0]: "away"})
    assert clean_forced(s, {s.game_id[1]: "sim", s.game_id[2]: "tie"}) == {s.game_id[2]: "tie"}


def test_tie_rate_matches_model(sched):
    inp = sim_inputs(L, sched, p_home=0.5, p_tie=0.05)
    br = simulate_batch(inp, 2000, np.random.default_rng(1))
    rate = (br.hp == br.ap).mean()
    assert rate == pytest.approx(0.05, abs=0.005)
    # ties count as half a win in the percentage
    st = br.standings
    assert np.allclose(st.pct, (st.W + 0.5 * st.T) / 17)
    # no ties in the postseason: every playoff game has exactly one winner
    assert ((br.playoffs.max_round() == 5).sum(1) == 1).all()


def test_completed_games_kept(sched):
    df = full_schedule(L)
    df.loc[:99, "home_score"] = 30
    df.loc[:99, "away_score"] = 3
    s = Schedule.from_frame(L, df)
    br = simulate_batch(sim_inputs(L, s), 500, np.random.default_rng(0))
    assert (br.hp[:, :100] == 30).all() and (br.ap[:, :100] == 3).all()


def test_playoff_reseeding():
    seeds = np.array([[list(range(0, 7)), list(range(16, 23))]])
    P = np.full((32, 32), 0.5)
    # lower seeds always win the wild card round
    for lo in (4, 5, 6, 20, 21, 22):
        P[:, lo] = 0.0
        P[lo, :] = 1.0
    po = simulate_playoffs(seeds, P, P, np.random.default_rng(0))
    # winners: seeds 5,6,7 (teams 4,5,6). Seed 1 hosts the lowest remaining seed (7 -> team 6)
    assert tuple(po.div_games[0, 0, 0]) == (0, 6)
    assert tuple(po.div_games[0, 0, 1]) == (4, 5)  # seed 5 hosts seed 6
    assert tuple(po.wc_games[0, 0, 0]) == (1, 6) and tuple(po.wc_games[0, 0, 2]) == (3, 4)


def test_playoff_forced_results():
    seeds = np.array([[list(range(0, 7)), list(range(16, 23))]] * 50)
    P = np.full((32, 32), 0.99)
    f = no_forced()
    f[0, 1, 6] = f[0, 6, 1] = 6  # seed 7 upsets seed 2 in reality
    po = simulate_playoffs(seeds, P, P, np.random.default_rng(0), f)
    assert (po.wc_win[:, 0, 0] == 6).all()


def test_eliminated_team_never_wins(sched):
    df = full_schedule(L)
    # T00 has lost every game; give 7+ AFC teams (incl. T01, same division) enough wins
    played = []
    for i, r in df.iterrows():
        if "T00" in (r.home_team, r.away_team):
            df.loc[i, ["home_score", "away_score"]] = [0, 10] if r.home_team == "T00" else [10, 0]
            played.append(i)
    for i, r in df.iterrows():
        if i in played or len(played) > 150:
            continue
        h = int(r.home_team[1:])
        if L.conf[h] == 0 and h in (1, 4, 5, 8, 9, 12, 13):
            df.loc[i, ["home_score", "away_score"]] = [20, 10]
            played.append(i)
    s = Schedule.from_frame(L, df)
    elim = proven_eliminated(L, s)
    assert elim[0]
    summ = run_simulation(sim_inputs(L, s), 2000, seed=1, batch_size=1000, workers=1)
    assert summ.reach[0, 1] == 0 and summ.reach[0, 5] == 0
    res = simulate_until(sim_inputs(L, s), 0, max_sims=3000, seed=1, batch_size=1000)
    assert not res.found and res.sims_run == 3000 and res.failures == 3000


def test_cope_stops_at_first_title(inputs):
    team = int(np.argsort(inputs.p_neutral.mean(axis=1))[-4])  # a good, not dominant, team
    res = simulate_until(inputs, team, max_sims=200_000, seed=5, batch_size=500)
    assert res.found
    assert res.failures == res.sims_run - 1
    assert res.season["champion"] == team
    # replay the batches to confirm no earlier season had a title
    from src.simulation import batch_plan

    sizes = batch_plan(200_000, 500)
    children = np.random.SeedSequence(5).spawn(len(sizes))
    seen = 0
    for size, child in zip(sizes, children):
        br = simulate_batch(inputs, size, np.random.default_rng(child))
        hits = np.flatnonzero(br.playoffs.champion == team)
        if hits.size:
            assert seen + hits[0] + 1 == res.sims_run
            break
        seen += size


def test_cope_index_and_drought():
    assert cope_index(0.9)[1] == "This might actually be our year."
    assert cope_index(0.6)[1] == "Cautiously delusional."
    assert cope_index(0.3)[1] == "The annual tradition continues."
    assert cope_index(0.15)[1] == "Advanced statistical denial."
    assert cope_index(0.05)[1] == "Certified Minnesota sports fan."
    assert cope_index(0.0)[0] == 100.0
    sb = pd.DataFrame({"game_type": ["SB", "SB"], "season": [2000, 2001], "home_team": ["MIN", "BUF"],
                       "away_team": ["BUF", "MIN"], "home_score": [10.0, 30.0], "away_score": [20.0, 3.0]})
    d = drought(sb, 2002)
    assert d["since"] == 1961 and d["last_complete"] == 2001 and d["seasons"] == 2001 - 1961 + 1
    sb.loc[1, ["home_score", "away_score"]] = [3.0, 30.0]  # a (test-only) title in 2001
    d = drought(sb, 2002)
    assert d["titles"] == [2001] and d["seasons"] == 0
    # pre-1999 titles come from the historical table; old franchises count from Super Bowl I
    d = drought(sb, 2002, team="DEN")
    assert d["titles"] == [1997, 1998] and d["since"] == 1999 and d["seasons"] == 3
    d = drought(sb, 2002, team="CLE")  # founded 1946, never won; 1996-98 suspended
    assert d["since"] == 1946 and d["seasons"] == 2001 - 1946 + 1 - 3 and not d["ever_won"]
    d = drought(sb, 2002, team="HOU")  # founded 2002, no completed seasons yet in this toy data
    assert d["seasons"] == 0


def test_scenario_comparison(inputs, sched):
    base = run_simulation(inputs, 2000, seed=3, batch_size=1000, workers=1)
    team = 0
    forced = {}
    for g in np.flatnonzero((sched.home == team) | (sched.away == team)):
        forced[sched.game_id[g]] = "away" if sched.home[g] == team else "home"  # team loses everything
    scen = run_simulation(inputs, 2000, seed=3, forced=forced, batch_size=1000, workers=1)
    df = compare(base, scen, L).set_index("team")
    assert df.loc["T00", "playoff_after"] < df.loc["T00", "playoff_before"]
    assert df.loc["T00", "sb_after"] == 0
    assert df["sb_after"].sum() == pytest.approx(1.0)


def _brute_force_alive(league, sched):
    """Optimistic playoff check by enumerating every outcome (home win / away win / tie) of the
    remaining games. Independent of src.elimination: it does not assume a team wins out."""
    from itertools import product

    from src.elimination import current_points

    rem = np.flatnonzero(~sched.completed)
    combos = np.array(list(product((0, 1, 2), repeat=len(rem))))  # 0 home win, 1 away win, 2 tie
    pts = np.tile(current_points(sched), (len(combos), 1))
    for k, g in enumerate(rem):
        h, a = sched.home[g], sched.away[g]
        pts[:, h] += np.select([combos[:, k] == 0, combos[:, k] == 2], [2, 1], 0)
        pts[:, a] += np.select([combos[:, k] == 1, combos[:, k] == 2], [2, 1], 0)
    alive = np.zeros(32, dtype=bool)
    for t in range(32):
        conf_divs = league.conf_divs(league.conf[t])
        above = pts > pts[:, [t]]
        div_rivals = [i for i in range(32) if league.div[i] == league.div[t] and i != t]
        win_div = ~above[:, div_rivals].any(axis=1)
        extra = sum(np.maximum(0, above[:, [i for i in league.div_teams(d) if i != t]].sum(axis=1) - 1)
                    for d in conf_divs)
        alive[t] = (win_div | (extra <= 2)).any()
    return alive


# seeds whose late-season AFC races contain teams that only the exact check can rule out
@pytest.mark.parametrize("seed", [0, 3, 41, 55])
def test_exact_elimination_matches_brute_force(seed):
    from src.elimination import playoff_eliminated

    rng = np.random.default_rng(seed)
    df = full_schedule(L)
    strength = rng.normal(0, 0.8, 32)
    afc = [i for i, r in df.iterrows() if L.conf[L.index[r.home_team]] == 0 and L.conf[L.index[r.away_team]] == 0]
    remaining = set(rng.choice(afc, size=10, replace=False))
    for i, r in df.iterrows():
        if i in remaining:
            continue
        d = strength[L.index[r.home_team]] - strength[L.index[r.away_team]]
        u = rng.random()
        if u < 0.01:
            df.loc[i, ["home_score", "away_score"]] = [17, 17]
        elif u < 1 / (1 + np.exp(-d)):
            df.loc[i, ["home_score", "away_score"]] = [24, 10]
        else:
            df.loc[i, ["home_score", "away_score"]] = [10, 24]
    s = Schedule.from_frame(L, df)
    exact = playoff_eliminated(L, s)
    assert (exact == ~_brute_force_alive(L, s)).all()
    old = proven_eliminated(L, s)
    assert (old <= exact).all() and (exact & ~old).any()  # strictly stronger than the old sufficient rule
    if exact.any():  # flagged teams never reach the playoffs in simulation either
        summ = run_simulation(sim_inputs(L, s), 1000, seed=seed, batch_size=1000, workers=1)
        assert (summ.reach[exact, 1] == 0).all()
