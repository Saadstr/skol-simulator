"""Model tuning, chronological backtesting and metrics."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score, roc_curve

from .feature_engineering import LR_FEATURES, XGB_FEATURES
from .models import EloModel, make_logreg, make_xgb


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p > 0.5)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        out.append({"bin": b, "mean_pred": float(p[m].mean()), "observed": float(y[m].mean()), "n": int(m.sum())})
    return out


def roc_points(y: np.ndarray, p: np.ndarray, max_points: int = 200) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    if len(fpr) > max_points:
        keep = np.linspace(0, len(fpr) - 1, max_points).astype(int)
        fpr, tpr = fpr[keep], tpr[keep]
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist()}


def market_prob(games: pd.DataFrame) -> np.ndarray:
    """No-vig home win probability from closing moneylines (reference only, never used by the simulator)."""
    def implied(ml):
        ml = ml.astype(float)
        return np.where(ml < 0, -ml / (-ml + 100.0), 100.0 / (ml + 100.0))

    h, a = implied(games["home_moneyline"]), implied(games["away_moneyline"])
    return h / (h + a)


def _season_folds(seasons: np.ndarray, valid: tuple[int, ...]):
    for v in valid:
        yield seasons < v, seasons == v


def tune_logreg(X, y, seasons, valid) -> tuple[float, list[dict]]:
    rows = []
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        lls = []
        for tr, va in _season_folds(seasons, valid):
            m = make_logreg(C).fit(X.loc[tr, LR_FEATURES], y[tr])
            lls.append(log_loss(y[va], m.predict_proba(X.loc[va, LR_FEATURES])[:, 1]))
        rows.append({"C": C, "cv_log_loss": float(np.mean(lls))})
    best = min(rows, key=lambda r: r["cv_log_loss"])
    return best["C"], rows


def tune_xgb(X, y, seasons, valid) -> tuple[dict, list[dict]]:
    grid = {
        "max_depth": [1, 2, 3],
        "n_estimators": [200, 400],
        "learning_rate": [0.02, 0.05],
        "min_child_weight": [5, 20],
    }
    rows = []
    for vals in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), vals))
        lls = []
        for tr, va in _season_folds(seasons, valid):
            m = make_xgb(**params).fit(X.loc[tr, XGB_FEATURES], y[tr])
            lls.append(log_loss(y[va], m.predict_proba(X.loc[va, XGB_FEATURES])[:, 1]))
        rows.append({**params, "cv_log_loss": float(np.mean(lls))})
    best = min(rows, key=lambda r: r["cv_log_loss"])
    return {k: best[k] for k in grid}, sorted(rows, key=lambda r: r["cv_log_loss"])


def backtest(X, y, games, elo_params, lr_C, xgb_params, test_seasons) -> pd.DataFrame:
    """Expanding-window backtest: for each season S, fit on seasons < S and predict S."""
    seasons = games["season"].to_numpy()
    out = []
    elo = EloModel(elo_params)
    for s in test_seasons:
        tr, te = seasons < s, seasons == s
        if te.sum() == 0:
            continue
        lr = make_logreg(lr_C).fit(X.loc[tr, LR_FEATURES], y[tr])
        xg = make_xgb(**xgb_params).fit(X.loc[tr, XGB_FEATURES], y[tr])
        Xt = X.loc[te]
        frame = pd.DataFrame(
            {
                "game_id": games.loc[te, "game_id"].to_numpy(),
                "season": s,
                "game_type": games.loc[te, "game_type"].to_numpy(),
                "y": y[te],
                "elo": elo.predict_proba(Xt)[:, 1],
                "logreg": lr.predict_proba(Xt[LR_FEATURES])[:, 1],
                "xgboost": xg.predict_proba(Xt[XGB_FEATURES])[:, 1],
                "market": market_prob(games.loc[te]),
            }
        )
        frame["ensemble"] = frame[["elo", "logreg", "xgboost"]].mean(axis=1)
        out.append(frame)
    return pd.concat(out, ignore_index=True)


def summarize_backtest(bt: pd.DataFrame, complete_seasons: list[int], models: list[str]) -> dict:
    pooled = bt[bt["season"].isin(complete_seasons)]
    summary = {"pooled": {}, "by_season": [], "calibration": {}, "roc": {}}
    for m in models + ["market"]:
        sub = pooled.dropna(subset=[m])
        summary["pooled"][m] = metrics(sub["y"].to_numpy(), sub[m].to_numpy())
        summary["calibration"][m] = calibration_table(sub["y"].to_numpy(), sub[m].to_numpy())
        summary["roc"][m] = roc_points(sub["y"].to_numpy(), sub[m].to_numpy())
    for s, g in bt.groupby("season"):
        for m in models + ["market"]:
            sub = g.dropna(subset=[m])
            if len(sub) == 0:
                continue
            summary["by_season"].append({"season": int(s), "model": m, **metrics(sub["y"].to_numpy(), sub[m].to_numpy())})
    return summary
