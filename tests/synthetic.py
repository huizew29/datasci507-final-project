"""Synthetic FRED-format files for tests (no network needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def write_synthetic_fred(data_dir: str | Path, seed: int = 0, start="2016-11-01", end="2026-11-30") -> None:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    # two-regime stochastic volatility shared by both indices
    regime = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = 0.995 if regime[t - 1] == 0 else 0.97
        regime[t] = regime[t - 1] if rng.random() < stay else 1 - regime[t - 1]
    sig = np.where(regime == 1, 0.025, 0.009)
    z = rng.standard_normal((n, 2))
    spx_r = sig * z[:, 0]
    ndx_r = 1.25 * sig * (0.85 * z[:, 0] + np.sqrt(1 - 0.85**2) * z[:, 1])
    spx = 2200 * np.exp(np.cumsum(spx_r))
    ndx = 4800 * np.exp(np.cumsum(ndx_r))
    holes_n = rng.choice(n, 90, replace=False)
    holes_s = rng.choice(n, 90, replace=False)
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    for name, vals, holes in (("NASDAQ100", ndx, holes_n), ("SP500", spx, holes_s)):
        col = pd.Series(np.round(vals, 2)).astype(object)
        col[holes] = ""
        pd.DataFrame({"observation_date": dates.strftime("%Y-%m-%d"), name: col}).to_csv(d / f"{name}.csv", index=False)
