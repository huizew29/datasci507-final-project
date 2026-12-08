"""Loss functions, Diebold-Mariano tests and episode analysis.

QLIKE follows Patton (2011) with the realized variance as the proxy and the
squared volatility forecast as h:  QLIKE = s2/h - ln(s2/h) - 1  (zero for a
perfect forecast). It is scale-free, so volatilities in percentage points
can be used directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def abs_error(y, f):
    return np.abs(np.asarray(y) - np.asarray(f))


def sq_error(y, f):
    return (np.asarray(y) - np.asarray(f)) ** 2


def qlike(y, f):
    ratio = np.asarray(y) ** 2 / np.asarray(f) ** 2
    return ratio - np.log(ratio) - 1


LOSSES = {"MAE": abs_error, "QLIKE": qlike}


def metrics_table(y: pd.Series, forecasts: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for m in forecasts:
        f = forecasts[m]
        rows[m] = {
            "n": int(f.notna().sum()),
            "MAE": abs_error(y, f).mean(),
            "RMSE": np.sqrt(sq_error(y, f).mean()),
            "QLIKE": qlike(y, f).mean(),
        }
    return pd.DataFrame(rows).T


def dm_test(loss_a, loss_b, h: int = 1) -> dict:
    """Diebold-Mariano test of equal expected loss, two-sided.

    ``d = loss_a - loss_b`` (positive mean favours model b). The long-run
    variance uses autocovariances up to lag h-1 (rectangular kernel, falling
    back to Bartlett weights if the estimate is not positive), and the
    statistic gets the Harvey-Leybourne-Newbold small-sample correction with
    a t(n-1) reference distribution. If the two loss series agree to within
    floating-point noise the statistic is undefined and NaN is returned.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = d.size
    if np.all(np.abs(d) < 1e-9):  # identical forecasts: the test is undefined
        return {"mean_diff": 0.0, "dm_stat": np.nan, "p_value": np.nan, "n": n}
    dbar = d.mean()
    dc = d - dbar
    gamma = [dc @ dc / n] + [dc[k:] @ dc[:-k] / n for k in range(1, h)]
    lrv = gamma[0] + 2 * sum(gamma[1:])
    if lrv <= 0:
        lrv = gamma[0] + 2 * sum((1 - k / h) * g for k, g in enumerate(gamma[1:], start=1))
    stat = dbar / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"mean_diff": dbar, "dm_stat": stat, "p_value": p, "n": n}


def dm_table(y: pd.Series, forecasts: pd.DataFrame, pairs, h: int = 1) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        for name, loss in LOSSES.items():
            r = dm_test(loss(y, forecasts[a]), loss(y, forecasts[b]), h=h)
            rows.append({"comparison": f"{a} vs {b}", "loss": name, **r})
    return pd.DataFrame(rows)


def find_episodes(y: pd.Series, threshold: float, max_gap: int = 5, min_len: int = 3) -> list[tuple]:
    """Group origins whose realized target exceeds ``threshold`` into episodes.

    Runs separated by at most ``max_gap`` sessions are merged; runs shorter
    than ``min_len`` origins are dropped. Returns (first, last) date pairs.
    """
    pos = np.flatnonzero(y.to_numpy() >= threshold)
    if pos.size == 0:
        return []
    groups, start, prev = [], pos[0], pos[0]
    for p in pos[1:]:
        if p - prev > max_gap:
            groups.append((start, prev))
            start = p
        prev = p
    groups.append((start, prev))
    return [(y.index[a], y.index[b]) for a, b in groups if b - a + 1 >= min_len]
