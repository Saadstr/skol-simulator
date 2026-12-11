"""Models B and C (logistic regression, XGBoost), the Elo wrapper, ensembles,
and the tie/score models used by the simulator.

Every model predicts P(home team wins | game is not tied). Ties are handled by a
separate, explicitly documented tie model (:class:`TieModel`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import MODEL_DIR
from .elo import EloParams, win_prob
from .feature_engineering import LR_FEATURES, XGB_FEATURES

MODEL_NAMES = {
    "elo": "Elo",
    "logreg": "Logistic regression",
    "xgboost": "XGBoost",
    "ensemble": "Ensemble (mean of all three)",
}


class EloModel:
    """Elo as a predictor: rating difference plus the tuned home edge (no fitting)."""

    def __init__(self, params: EloParams):
        self.params = params

    def fit(self, X, y):  # noqa: D401 - Elo is not refit on features
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = win_prob(X["elo_diff"].to_numpy() + self.params.hfa * X["home_field"].to_numpy())
        return np.column_stack([1 - p, p])


def make_logreg(C: float = 0.1) -> Pipeline:
    """L2-regularized logistic regression on standardized features (inverse strength C)."""
    import inspect

    if "alpha" in inspect.signature(LogisticRegression).parameters:  # scikit-learn >= 1.10
        clf = LogisticRegression(alpha=1.0 / C, max_iter=5000)
    else:
        clf = LogisticRegression(C=C, max_iter=5000)
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def make_xgb(**params) -> XGBClassifier:
    base = dict(
        n_estimators=300, max_depth=2, learning_rate=0.03, min_child_weight=5, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=5.0, objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", random_state=0, n_jobs=4,
    )
    base.update(params)
    return XGBClassifier(**base)


@dataclass
class TieModel:
    """Regular-season tie probability.

    P(tie) = base_rate * closeness / mean_closeness, closeness = 4 p (1 - p), where p is
    the model's P(home win | no tie) and base_rate is the observed regular-season tie
    rate since the 2017 overtime change. Evenly matched games are a little more likely
    to tie; the scaling keeps the league-wide rate equal to the observed rate.
    P(home win) = (1 - P(tie)) * p. Postseason games never tie.
    """

    base_rate: float
    mean_closeness: float
    since_season: int
    n_ties: int
    n_games: int

    def tie_prob(self, p_home: np.ndarray) -> np.ndarray:
        close = 4.0 * p_home * (1.0 - p_home)
        return np.clip(self.base_rate * close / max(self.mean_closeness, 1e-9), 0.0, 2.0 * self.base_rate)


@dataclass
class ScoreModel:
    """Score generator used only for points-based tiebreakers.

    Given P(home win | no tie) = p, the expected margin is mu = sigma * Phi^-1(p). The
    margin is drawn from Normal(mu, sigma) truncated to the sampled winner's side and
    rounded away from zero; the total is Normal(total_mean, total_sd). Both values are
    estimated from recent regular seasons.
    """

    margin_sd: float
    total_mean: float
    total_sd: float


@dataclass
class ModelBundle:
    models: dict
    default: str
    elo_params: EloParams
    tie_model: TieModel
    score_model: ScoreModel
    trained_through: str
    evaluation: dict = field(default_factory=dict)

    def predict(self, name: str, X: pd.DataFrame) -> np.ndarray:
        if name == "ensemble":
            return np.mean([self.predict(n, X) for n in ("elo", "logreg", "xgboost")], axis=0)
        model = self.models[name]
        cols = XGB_FEATURES if name == "xgboost" else LR_FEATURES
        return model.predict_proba(X[cols])[:, 1]

    def save(self, path=None) -> None:
        path = path or MODEL_DIR / "model_bundle.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=None) -> "ModelBundle":
        path = path or MODEL_DIR / "model_bundle.joblib"
        return joblib.load(path)
