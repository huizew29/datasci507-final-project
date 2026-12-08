"""Checks for date alignment, target construction and label boundaries.

Run with:  python -m pytest -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic import write_synthetic_fred  # noqa: E402
from volregime.data import load_closes, log_returns  # noqa: E402
from volregime.evaluation import dm_test, qlike  # noqa: E402
from volregime.features import (  # noqa: E402
    HORIZON,
    LOOKBACK,
    build_dataset,
    check_no_leakage,
    chronological_split,
    max_drawdown,
)
from volregime.models import cv_folds, fit_predict  # noqa: E402
from volregime.states import MarketState  # noqa: E402


@pytest.fixture(scope="module")
def closes(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    write_synthetic_fred(d)
    return load_closes(d)


@pytest.fixture(scope="module")
def ds(closes):
    return build_dataset(closes)


def test_alignment_drops_blanks_and_unmatched(closes):
    assert closes.notna().all().all()
    assert closes.index.is_monotonic_increasing and not closes.index.has_duplicates


def test_origin_count(closes, ds):
    assert len(ds) == len(closes) - LOOKBACK - HORIZON


def test_target_uses_next_five_returns_only(closes, ds):
    r = log_returns(closes)["ndx"]
    t = ds.index[100]
    pos = closes.index.get_loc(t)
    fwd = r.iloc[pos + 1 : pos + 1 + HORIZON]
    expected = 100 * np.sqrt(252 / HORIZON * (fwd**2).sum())
    assert ds.loc[t, "target"] == pytest.approx(expected)
    assert ds.loc[t, "target_end"] == closes.index[pos + HORIZON]


def test_trailing_vol5_at_t_plus_5_equals_target(ds):
    # the identity M5 relies on
    a = ds["target"].iloc[:-HORIZON].to_numpy()
    b = ds["ndx_vol5"].shift(-HORIZON).iloc[:-HORIZON].to_numpy()
    np.testing.assert_allclose(a, b)


def test_max_drawdown_simple():
    p = pd.Series([100, 110, 99, 105, 120, 90.0] + [120] * 14)
    assert max_drawdown(p, 20).iloc[-1] == pytest.approx(25.0)


def test_split_and_folds_have_no_leakage(ds):
    sp = chronological_split(ds, holdout_start=f"{ds.index[-484]:%Y-%m-%d}")
    assert len(sp.gap) == HORIZON and len(sp.holdout) == 484
    assert sp.dev["target_end"].max() < sp.holdout.index.min()
    for tr, va in cv_folds(sp.dev):
        assert tr["target_end"].max() < va.index.min()


def test_leakage_check_raises(ds):
    with pytest.raises(AssertionError):
        check_no_leakage(ds.iloc[:200], ds.iloc[198:300])


def test_states_ordered_by_volatility(ds):
    ms = MarketState(2).fit(ds.iloc[:1500])
    s = ms.predict(ds.iloc[:1500])
    v = ds.iloc[:1500].groupby(s)["spx_vol20"].mean()
    assert v.loc[1] > v.loc[0]
    assert set(ms.indicators(ds.iloc[1500:]).columns) == {"state_1"}


def test_models_run(ds):
    tr, te = ds.iloc[:800], ds.iloc[810:900]
    for m in ["M0", "M1", "M2", "M3", "M4"]:
        p = fit_predict(m, tr, te, {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.1})
        assert p.notna().all() and (p > 0).all()


def test_qlike_zero_at_truth_and_dm_sign():
    y = np.array([10.0, 20, 30])
    assert np.allclose(qlike(y, y), 0)
    rng = np.random.default_rng(1)
    la, lb = rng.random(200) + 0.5, rng.random(200)
    r = dm_test(la, lb)
    assert r["mean_diff"] > 0 and r["p_value"] < 0.01
