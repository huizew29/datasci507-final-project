"""Forecast specifications M0-M4 (M5, Chronos-Bolt, lives in scripts/run_chronos.py).

| Model | Inputs                                     |
|-------|--------------------------------------------|
| M0    | trailing 20-day Nasdaq-100 volatility      |
| M1    | linear regression, Nasdaq-100 + S&P 500    |
| M2    | gradient boosting, Nasdaq-100 only         |
| M3    | gradient boosting, Nasdaq-100 + S&P 500    |
| M4    | M3 inputs plus the K-means S&P 500 state    |
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import HORIZON, NDX_FEATURES, SPX_FEATURES, check_no_leakage
from .states import MarketState

MIN_FORECAST = 1.0  # pp; keeps QLIKE finite if a regression predicts ~0
TRAINED = ["M1", "M2", "M3", "M4"]

PARAM_GRID = {
    "max_depth": [2, 3, 4],
    "learning_rate": [0.01, 0.03, 0.1],
    "n_estimators": [100, 300, 600],
}
FIXED_GBR = {"min_samples_leaf": 20, "subsample": 1.0, "random_state": 0}


def feature_list(model: str) -> list[str]:
    return {
        "M1": NDX_FEATURES + SPX_FEATURES,
        "M2": NDX_FEATURES,
        "M3": NDX_FEATURES + SPX_FEATURES,
        "M4": NDX_FEATURES + SPX_FEATURES,
        "M2S": NDX_FEATURES,  # supplementary: Nasdaq-100 features + state only
    }[model]


def uses_state(model: str) -> bool:
    return model in ("M4", "M2S")


def fit_predict(
    model: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    gbr_params: dict | None = None,
    n_states: int = 2,
    return_model: bool = False,
):
    """Fit ``model`` on ``train`` and forecast every origin of ``test``.

    With ``return_model=True`` also returns the fitted estimator and the
    names of its input columns.
    """
    if model == "M0":
        pred = test["ndx_vol20"].to_numpy()
        return pd.Series(np.maximum(pred, MIN_FORECAST), index=test.index, name=model)

    check_no_leakage(train, test)
    cols = feature_list(model)
    Xtr, Xte = train[cols], test[cols]
    if uses_state(model):
        ms = MarketState(n_states=n_states).fit(train)
        Xtr = pd.concat([Xtr, ms.indicators(train)], axis=1)
        Xte = pd.concat([Xte, ms.indicators(test)], axis=1)

    if model == "M1":
        est = make_pipeline(StandardScaler(), LinearRegression())
    else:
        est = GradientBoostingRegressor(**FIXED_GBR, **(gbr_params or {}))
    est.fit(Xtr.to_numpy(), train["target"].to_numpy())
    pred = pd.Series(np.maximum(est.predict(Xte.to_numpy()), MIN_FORECAST), index=test.index, name=model)
    if return_model:
        return pred, est, list(Xtr.columns)
    return pred


def cv_folds(dev: pd.DataFrame, n_splits: int = 5, gap: int = HORIZON):
    """Expanding-window folds with a five-session gap (leakage-checked)."""
    tss = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    for tr, va in tss.split(dev):
        train, valid = dev.iloc[tr], dev.iloc[va]
        check_no_leakage(train, valid)
        yield train, valid


def tune_gbr(dev: pd.DataFrame, model: str = "M3", n_splits: int = 5) -> tuple[dict, pd.DataFrame]:
    """Grid search on the development folds; criterion = mean validation MAE."""
    folds = list(cv_folds(dev, n_splits))
    rows = []
    keys = list(PARAM_GRID)
    for values in itertools.product(*PARAM_GRID.values()):
        params = dict(zip(keys, values))
        maes = [
            np.mean(np.abs(fit_predict(model, tr, va, params) - va["target"])) for tr, va in folds
        ]
        rows.append({**params, "mean_val_mae": float(np.mean(maes)), **{f"fold{i+1}": m for i, m in enumerate(maes)}})
    grid = pd.DataFrame(rows).sort_values("mean_val_mae").reset_index(drop=True)
    best = {k: (int(grid.loc[0, k]) if k != "learning_rate" else float(grid.loc[0, k])) for k in keys}
    return best, grid


def cv_scores(dev: pd.DataFrame, params: dict, models=("M0", "M1", "M2", "M3", "M4")) -> pd.DataFrame:
    """Validation MAE of every model on the development folds (for reporting)."""
    rows = []
    for i, (tr, va) in enumerate(cv_folds(dev)):
        for m in models:
            p = fit_predict(m, tr, va, params)
            rows.append({"fold": i + 1, "model": m, "mae": float(np.mean(np.abs(p - va["target"])))})
    return pd.DataFrame(rows)
