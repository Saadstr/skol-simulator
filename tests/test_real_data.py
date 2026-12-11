"""Tests against real nflverse data: leakage, historical seeding, live-season invariants."""
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import FeatureBuilder, LR_FEATURES, XGB_FEATURES
from src.simulation import run_simulation
from src.standings import League, Schedule, compute_standings
from src.tiebreakers import TiebreakContext, seed_conference


def test_current_season_detected(real_data):
    s = real_data.schedules
    assert real_data.current_season == s["season"].max()
    assert len(real_data.teams) == 32
    assert real_data.last_updated


def test_features_do_not_see_the_game_or_the_future(real_data):
    sched = real_data.schedules[real_data.schedules["season"].between(2019, 2021)].reset_index(drop=True)
    ts, qb = real_data.team_stats, real_data.qb_stats
    fb = FeatureBuilder(sched, ts, qb)
    target = sched[(sched["season"] == 2020) & (sched["week"] == 9)].iloc[0]
    before = fb.game_features(sched[sched["game_id"] == target["game_id"]])

    # scramble the target game and everything after it (scores, team stats, QB stats)
    later = sched["gameday"] >= target["gameday"]
    s2 = sched.copy()
    s2.loc[later, ["home_score", "away_score"]] = s2.loc[later, ["away_score", "home_score"]].to_numpy() + 17
    later_ids = set(s2.loc[later, "game_id"])
    ts2 = ts.copy()
    ts2.loc[ts2["game_id"].isin(later_ids), ["passing_epa", "rushing_epa"]] = 99.0
    qb2 = qb.copy()
    qb2.loc[qb2["game_id"].isin(later_ids), "passing_epa"] = -99.0
    fb2 = FeatureBuilder(s2, ts2, qb2)
    after = fb2.game_features(s2[s2["game_id"] == target["game_id"]])
    pd.testing.assert_frame_equal(before[XGB_FEATURES], after[XGB_FEATURES])


def test_backtest_never_trains_on_the_test_season(real_data):
    from src.elo import EloParams
    from src.evaluation import backtest

    fb = FeatureBuilder(real_data.schedules[real_data.schedules["season"] <= 2021], real_data.team_stats,
                        real_data.qb_stats)
    X, y, games = fb.training_frame(2015)
    X, games = X.reset_index(drop=True), games.reset_index(drop=True)
    a = backtest(X, y, games, EloParams(), 1.0, {"n_estimators": 50}, [2021])
    y2 = y.copy()
    y2[(games["season"] == 2021).to_numpy()] = 1 - y2[(games["season"] == 2021).to_numpy()]
    b = backtest(X, y2, games, EloParams(), 1.0, {"n_estimators": 50}, [2021])
    for m in ("elo", "logreg", "xgboost"):
        assert np.allclose(a[m], b[m])


@pytest.mark.parametrize("season", [2020, 2021, 2022, 2023, 2024, 2025])
def test_historical_seeding_matches_real_playoffs(real_data, season):
    """Seeds from our standings + tiebreakers must reproduce the real wild card round:
    the same 14 teams, the same bye team per conference, and the exact 2v7, 3v6, 4v5
    pairings with the higher seed hosting."""
    s = real_data.schedules
    games = s[(s["season"] == season)]
    reg = games[(games["game_type"] == "REG") & games["home_score"].notna()]
    league = League.from_teams(real_data.teams)
    sched = Schedule.from_frame(league, reg)
    st = compute_standings(league, sched, sched.home_pts[None, :], sched.away_pts[None, :])
    ctx = TiebreakContext(league, st, 0, np.random.default_rng(0))
    idx = league.index
    wc = games[games["game_type"] == "WC"]
    div = games[games["game_type"] == "DIV"]
    for c, name in ((0, "AFC"), (1, "NFC")):
        seeds = [league.teams[t] for t in seed_conference(ctx, c)]
        conf_wc = wc[wc["home_team"].map(lambda t: league.conf[idx[t]] == c)]
        actual = {(r.home_team, r.away_team) for r in conf_wc.itertuples()}
        expected = {(seeds[1], seeds[6]), (seeds[2], seeds[5]), (seeds[3], seeds[4])}
        assert actual == expected, f"{season} {name}: {seeds}"
        conf_div = div[div["home_team"].map(lambda t: league.conf[idx[t]] == c)]
        div_teams = set(conf_div["home_team"]) | set(conf_div["away_team"])
        wc_teams = {t for pair in actual for t in pair}
        assert div_teams - wc_teams == {seeds[0]}, f"{season} {name} bye"
        assert ctx.coin_tosses == 0


def test_live_season_invariants(season_ctx):
    inp = season_ctx.inputs(season_ctx.models.default)
    summ = run_simulation(inp, 3000, seed=11, batch_size=1000, workers=1)
    reach = summ.reach
    assert reach[:, 5].sum() == pytest.approx(1.0)
    assert reach[:, 4].sum() == pytest.approx(2.0)
    assert reach[:, 1].sum() == pytest.approx(14.0)
    assert ((reach >= 0) & (reach <= 1)).all()
    elim = season_ctx.eliminated()
    assert (reach[elim, 5] == 0).all() and (reach[elim, 1] == 0).all()
    # completed real games are never altered
    done = season_ctx.sched.completed
    for smp in summ.samples[:10]:
        assert (smp["hp"][done] == season_ctx.sched.home_pts[done]).all()


def test_live_probabilities_are_valid(season_ctx):
    for name in ("elo", "logreg", "xgboost", "ensemble"):
        p = season_ctx.game_probs(name)
        assert ((p > 0) & (p < 1)).all()
    inp = season_ctx.inputs(season_ctx.models.default)
    assert np.allclose(inp.p_neutral + inp.p_neutral.T, 1.0)
    assert set(LR_FEATURES) <= set(season_ctx.features.columns)


def test_drought_from_real_super_bowls(real_data):
    from src.copium import drought

    sched, season = real_data.schedules, real_data.current_season
    last = drought(sched, season, "MIN")["last_complete"]
    # Minnesota has never won: counted from the franchise's first season
    mn = drought(sched, season, "MIN")
    assert mn["since"] == 1961 and mn["seasons"] == last - 1961 + 1 and not mn["ever_won"]
    # titles after 1999 are read from the data (e.g. New England's six, Pittsburgh's last in the 2008 season)
    assert drought(sched, season, "NE")["titles"].count(2001) == 1
    assert len([s for s in drought(sched, season, "NE")["titles"] if s >= 1999]) == 6
    assert drought(sched, season, "PIT")["since"] == 2009
    # every team's drought is between 0 and the seasons since its franchise began
    from src.config import FRANCHISE_FIRST_SEASON

    for t in real_data.teams["team_abbr"]:
        d = drought(sched, season, t)
        assert 0 <= d["seasons"] <= last - FRANCHISE_FIRST_SEASON[t] + 1
