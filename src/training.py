"""End-to-end training: tune, backtest, pick the default model, fit final models."""
from __future__ import annotations

import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from .config import (
    ARTIFACT_DIR, BACKTEST_START, ELO_TUNE_SEASONS, MODEL_DIR, TRAIN_START, XGB_TUNE_VALID_SEASONS,
)
from .data_loader import DataBundle
from .elo import tune_elo
from .evaluation import backtest, summarize_backtest, tune_logreg, tune_xgb
from .feature_engineering import FeatureBuilder, LR_FEATURES, XGB_FEATURES
from .models import EloModel, ModelBundle, ScoreModel, TieModel, make_logreg, make_xgb

log = logging.getLogger(__name__)
MODELS = ["elo", "logreg", "xgboost", "ensemble"]


def _tie_and_score_models(sched: pd.DataFrame, games: pd.DataFrame, p_hist: np.ndarray, current: int):
    from scipy.special import ndtri

    reg = sched[(sched["game_type"] == "REG") & sched["home_score"].notna()]
    ot = reg[reg["season"] >= 2017]
    n_ties = int((ot["home_score"] == ot["away_score"]).sum())
    close = 4 * p_hist * (1 - p_hist)
    tie = TieModel(
        base_rate=n_ties / len(ot), mean_closeness=float(close.mean()), since_season=2017,
        n_ties=n_ties, n_games=int(len(ot)),
    )
    recent = reg[reg["season"] >= current - 5]
    total = (recent["home_score"] + recent["away_score"]).astype(float)
    # Residual margin spread: fixed point of sigma = sd(margin - sigma * Phi^-1(p)) using
    # the Elo probabilities of recent regular-season games.
    m = ((games["season"] >= current - 5) & (games["game_type"] == "REG")).to_numpy()
    margin = (games.loc[m, "home_score"] - games.loc[m, "away_score"]).to_numpy(float)
    z = ndtri(np.clip(p_hist[m], 1e-4, 1 - 1e-4))
    sigma = 13.5
    for _ in range(50):
        sigma = float(np.std(margin - sigma * z))
    score = ScoreModel(margin_sd=sigma, total_mean=float(total.mean()), total_sd=float(total.std()))
    return tie, score, float(margin.std())


def train_all(bundle: DataBundle, progress=None) -> ModelBundle:
    def step(msg):
        log.info(msg)
        if progress:
            progress(msg)

    sched = bundle.schedules
    current = bundle.current_season

    step("Tuning Elo on 2002-2009 only")
    elo_params, elo_grid = tune_elo(sched, ELO_TUNE_SEASONS)

    step("Building leakage-free features")
    fb = FeatureBuilder(sched, bundle.team_stats, bundle.qb_stats, elo_params)
    X, y, games = fb.training_frame(TRAIN_START)
    X = X.reset_index(drop=True)
    games = games.reset_index(drop=True)
    seasons = games["season"].to_numpy()

    step("Tuning logistic regression and XGBoost with season-based time-series CV")
    pre = seasons < BACKTEST_START
    lr_C, lr_grid = tune_logreg(X[pre].reset_index(drop=True), y[pre], seasons[pre], XGB_TUNE_VALID_SEASONS)
    xgb_params, xgb_grid = tune_xgb(X[pre].reset_index(drop=True), y[pre], seasons[pre], XGB_TUNE_VALID_SEASONS)

    step("Backtesting season by season (expanding window)")
    test_seasons = list(range(BACKTEST_START, current + 1))
    bt = backtest(X, y, games, elo_params, lr_C, xgb_params, test_seasons)
    complete = [s for s in test_seasons if s < current]
    summary = summarize_backtest(bt, complete, MODELS)
    default = min(MODELS, key=lambda m: summary["pooled"][m]["log_loss"])

    step("Fitting final models on every completed game")
    lr = make_logreg(lr_C).fit(X[LR_FEATURES], y)
    xg = make_xgb(**xgb_params).fit(X[XGB_FEATURES], y)
    elo = EloModel(elo_params)

    p_hist = elo.predict_proba(X)[:, 1]
    tie, score, raw_margin_sd = _tie_and_score_models(sched, games, p_hist, current)

    coefs = dict(zip(LR_FEATURES, lr.named_steps["clf"].coef_[0].tolist()))
    gain = xg.get_booster().get_score(importance_type="gain")
    importance = {
        "logreg_std_coef": coefs,
        "xgboost_gain": {f: float(gain.get(f, 0.0)) for f in XGB_FEATURES},
    }
    last_game = sched.loc[sched["home_score"].notna(), "gameday"].max()
    evaluation = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "train_start": TRAIN_START,
        "backtest_seasons": test_seasons,
        "complete_backtest_seasons": complete,
        "current_season": current,
        "default_model": default,
        "selection_rule": "lowest pooled out-of-sample log loss over complete backtest seasons",
        "elo_params": elo_params.to_dict(),
        "elo_grid_top": elo_grid.head(5).to_dict("records"),
        "logreg_C": lr_C,
        "logreg_grid": lr_grid,
        "xgb_params": xgb_params,
        "xgb_grid_top": xgb_grid[:5],
        "n_train_games_final": int(len(y)),
        "importance": importance,
        "tie_model": tie.__dict__,
        "score_model": {**score.__dict__, "raw_margin_sd": raw_margin_sd},
        **summary,
    }
    mb = ModelBundle(
        models={"elo": elo, "logreg": lr, "xgboost": xg},
        default=default,
        elo_params=elo_params,
        tie_model=tie,
        score_model=score,
        trained_through=str(pd.Timestamp(last_game).date()),
        evaluation=evaluation,
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mb.save()
    (MODEL_DIR / "evaluation.json").write_text(json.dumps(evaluation, indent=2, default=float))
    bt.to_parquet(MODEL_DIR / "backtest_predictions.parquet", index=False)
    step(f"Done. Default model: {default}")
    return mb
