"""Glue between data, models and the simulator (shared by the app, scripts and tests)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data_loader import DataBundle
from .feature_engineering import FeatureBuilder
from .models import ModelBundle
from .playoffs import forced_from_schedule
from .simulation import SimInputs
from .elimination import playoff_eliminated
from .standings import League, Schedule


@dataclass
class SeasonContext:
    data: DataBundle
    models: ModelBundle
    fb: FeatureBuilder
    league: League
    sched: Schedule
    reg_games: pd.DataFrame  # current-season regular-season games (schedule order = Schedule order)
    post_games: pd.DataFrame
    features: pd.DataFrame  # features of reg_games
    _inputs: dict = field(default_factory=dict)
    _eliminated: np.ndarray | None = None

    @property
    def season(self) -> int:
        return self.data.current_season

    def game_probs(self, model: str) -> np.ndarray:
        return self.models.predict(model, self.features)

    def inputs(self, model: str) -> SimInputs:
        if model in self._inputs:
            return self._inputs[model]
        p = self.game_probs(model)
        q = self.models.tie_model.tie_prob(p)
        teams = list(self.league.teams)
        divs = dict(zip(teams, [self.league.div_names[d] for d in self.league.div]))
        idx = self.league.index

        def matrix(neutral: bool) -> np.ndarray:
            X = self.fb.hypothetical_games(teams, self.season, divs, neutral=neutral)
            pr = self.models.predict(model, X)
            m = np.full((32, 32), 0.5)
            for (h, a), v in zip(X.index, pr):
                m[idx[h], idx[a]] = v
            return m

        p_site = matrix(False)
        raw_neutral = matrix(True)
        p_neutral = (raw_neutral + (1 - raw_neutral.T)) / 2  # symmetric: P(a beats b) = 1 - P(b beats a)
        np.fill_diagonal(p_neutral, 0.5)
        inp = SimInputs(
            league=self.league, sched=self.sched, p_home=p, p_tie=q, p_home_site=p_site, p_neutral=p_neutral,
            score=self.models.score_model, forced_post=forced_from_schedule(self.post_games, idx), model_name=model,
        )
        self._inputs[model] = inp
        return inp

    def eliminated(self) -> np.ndarray:
        """Teams with no path to the Super Bowl title: mathematically out of the playoffs
        (see elimination.playoff_eliminated) or already knocked out of them."""
        if self._eliminated is not None:
            return self._eliminated.copy()
        out = playoff_eliminated(self.league, self.sched)
        idx = self.league.index
        done = self.post_games[self.post_games["home_score"].notna()]
        for _, g in done.iterrows():
            loser = g["away_team"] if g["home_score"] > g["away_score"] else g["home_team"]
            out[idx[loser]] = True
        if self.sched.completed.all() and len(done) > 0:
            alive = set(done["home_team"]) | set(done["away_team"])
            for t, i in idx.items():
                if t not in alive:
                    out[i] = True
        self._eliminated = out
        return out.copy()


def build_context(data: DataBundle, models: ModelBundle) -> SeasonContext:
    league = League.from_teams(data.teams)
    fb = FeatureBuilder(data.schedules, data.team_stats, data.qb_stats, models.elo_params)
    season = fb.sched[fb.sched["season"] == data.current_season]
    reg = season[season["game_type"] == "REG"].reset_index(drop=True)
    post = season[season["game_type"] != "REG"].reset_index(drop=True)
    sched = Schedule.from_frame(league, reg)
    feats = fb.game_features(reg)
    return SeasonContext(data, models, fb, league, sched, reg, post, feats)
