"""Loading and aligning the FRED daily index closes.

The two inputs are FRED's NASDAQ100 and SP500 series. FRED marks market
holidays with a blank close (an empty cell or a ".") so those rows are
dropped before the two series are joined on their common dates. Log returns
are computed only after the join, so every return spans two consecutive
*common* trading days.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
SERIES = {"ndx": "NASDAQ100", "spx": "SP500"}

# Sample window used in the proposal (FRED keeps only ten years of SP500).
SAMPLE_START = "2016-11-25"
SAMPLE_END = "2026-11-19"


def read_fred_csv(path: str | Path, series_id: str) -> pd.Series:
    """Read one FRED csv and return a float Series indexed by date.

    FRED's csv has a date column (``observation_date`` in current files,
    ``DATE`` in older ones) and a value column named after the series.
    Blank closes are returned as NaN and dropped by :func:`load_closes`.
    """
    raw = pd.read_csv(path, na_values=["."], keep_default_na=True)
    date_col = raw.columns[0]
    value_col = series_id if series_id in raw.columns else raw.columns[1]
    s = pd.Series(
        pd.to_numeric(raw[value_col], errors="coerce").to_numpy(),
        index=pd.to_datetime(raw[date_col]),
        name=series_id,
    )
    if s.index.has_duplicates:
        raise ValueError(f"{path}: duplicate dates")
    return s.sort_index()


def load_closes(
    data_dir: str | Path = "data",
    start: str | None = SAMPLE_START,
    end: str | None = SAMPLE_END,
) -> pd.DataFrame:
    """Return paired closes ``ndx`` and ``spx`` on their common dates."""
    data_dir = Path(data_dir)
    ndx = read_fred_csv(data_dir / "NASDAQ100.csv", "NASDAQ100").dropna()
    spx = read_fred_csv(data_dir / "SP500.csv", "SP500").dropna()
    closes = pd.concat({"ndx": ndx, "spx": spx}, axis=1, join="inner")
    if start is not None:
        closes = closes.loc[start:]
    if end is not None:
        closes = closes.loc[:end]
    closes.index.name = "date"
    if (closes <= 0).any().any():
        raise ValueError("non-positive close found")
    return closes


def log_returns(closes: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns between consecutive common dates (first row NaN)."""
    return np.log(closes).diff()
