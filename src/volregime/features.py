"""Predictors, the five-day target and the chronological split.

Conventions (all volatilities are annualized percentages):

* trailing k-day volatility at origin t uses returns r_{t-k+1}, ..., r_t:
  ``100 * sqrt(252/k * sum r^2)``;
* the target at origin t uses the *next* five returns r_{t+1}, ..., r_{t+5}
  with the same formula, so it is known only at the close of t+5;
* k-day cumulative return compares close t with close t-k;
* 20-day maximum drawdown is the largest percentage drop from an earlier
  peak to a later close among the latest 20 closes (reported as a positive
  percentage).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import log_returns

ANNUAL = 252
HORIZON = 5
LOOKBACK = 60  # longest rolling window, in returns

NDX_FEATURES = ["ndx_vol5", "ndx_vol20", "ndx_vol60", "ndx_ret5", "ndx_ret20", "ndx_mdd20"]
SPX_FEATURES = ["spx_vol5", "spx_vol20", "spx_ret20", "spx_mdd20"]
STATE_FEATURES = SPX_FEATURES  # inputs to K-means


def trailing_vol(r: pd.Series, k: int) -> pd.Series:
    return 100 * np.sqrt(ANNUAL / k * (r**2).rolling(k, min_periods=k).sum())


def forward_vol(r: pd.Series, h: int = HORIZON) -> pd.Series:
    """Realized volatility over the next ``h`` returns, aligned at the origin."""
    fwd_sum = (r**2).rolling(h, min_periods=h).sum().shift(-h)
    return 100 * np.sqrt(ANNUAL / h * fwd_sum)


def cum_return(p: pd.Series, k: int) -> pd.Series:
    return 100 * (p / p.shift(k) - 1)


def max_drawdown(p: pd.Series, window: int = 20) -> pd.Series:
    """Largest peak-to-later-trough drop inside each window of ``window`` closes."""

    def _mdd(x: np.ndarray) -> float:
        peak = np.maximum.accumulate(x)
        return float(np.max(1 - x / peak))

    return 100 * p.rolling(window, min_periods=window).apply(_mdd, raw=True)


def build_dataset(closes: pd.DataFrame) -> pd.DataFrame:
    """One row per forecast origin with all predictors and the target.

    Rows without a full 60-return lookback or a full five-day forward window
    are dropped. ``ndx_vol5`` (trailing five-day volatility) is also the
    series Chronos-Bolt receives as context.
    """
    r = log_returns(closes)
    out = pd.DataFrame(index=closes.index)
    for k in (5, 20, 60):
        out[f"ndx_vol{k}"] = trailing_vol(r["ndx"], k)
    out["ndx_ret5"] = cum_return(closes["ndx"], 5)
    out["ndx_ret20"] = cum_return(closes["ndx"], 20)
    out["ndx_mdd20"] = max_drawdown(closes["ndx"], 20)
    for k in (5, 20):
        out[f"spx_vol{k}"] = trailing_vol(r["spx"], k)
    out["spx_ret20"] = cum_return(closes["spx"], 20)
    out["spx_mdd20"] = max_drawdown(closes["spx"], 20)
    out["target"] = forward_vol(r["ndx"], HORIZON)
    # date of the last close that the target uses (for leakage checks)
    pos = np.arange(len(closes))
    end_pos = np.minimum(pos + HORIZON, len(closes) - 1)
    out["target_end"] = closes.index[end_pos]
    out = out.iloc[LOOKBACK : len(closes) - HORIZON]
    if out.drop(columns="target_end").isna().any().any():
        raise ValueError("missing values remain after trimming lookback and horizon")
    return out


@dataclass(frozen=True)
class Split:
    dev: pd.DataFrame
    gap: pd.DataFrame
    holdout: pd.DataFrame


def chronological_split(ds: pd.DataFrame, holdout_start: str = "2024-12-09", gap: int = HORIZON) -> Split:
    """Development / five-session gap / holdout, as in the proposal (Table 4)."""
    h0 = ds.index.get_indexer([pd.Timestamp(holdout_start)])[0]
    if h0 < 0:
        raise ValueError(f"{holdout_start} is not a forecast origin")
    split = Split(dev=ds.iloc[: h0 - gap], gap=ds.iloc[h0 - gap : h0], holdout=ds.iloc[h0:])
    check_no_leakage(split.dev, split.holdout)
    return split


def check_no_leakage(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """The last training label must end before the first test origin."""
    last_label = train["target_end"].max()
    first_origin = test.index.min()
    if not last_label < first_origin:
        raise AssertionError(f"leakage: training label ends {last_label:%Y-%m-%d} >= test origin {first_origin:%Y-%m-%d}")


def every_kth(index: pd.Index, k: int = HORIZON, offset: int = 0) -> pd.Index:
    """Every k-th origin starting at ``offset`` (disjoint five-day targets)."""
    return index[offset::k]
