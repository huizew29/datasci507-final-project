"""K-means market states built from S&P 500 conditions.

The scaler and the cluster centers are fitted on training origins only.
Clusters are relabelled so that state 0 has the lowest mean trailing 20-day
S&P 500 volatility and state K-1 the highest. Each date is then assigned to
its nearest center using only information available at that close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .features import STATE_FEATURES


class MarketState:
    def __init__(self, n_states: int = 2, random_state: int = 0, n_init: int = 20):
        self.n_states = n_states
        self.random_state = random_state
        self.n_init = n_init

    def fit(self, df: pd.DataFrame) -> "MarketState":
        X = df[STATE_FEATURES].to_numpy()
        self.scaler_ = StandardScaler().fit(X)
        self.kmeans_ = KMeans(self.n_states, n_init=self.n_init, random_state=self.random_state)
        raw = self.kmeans_.fit_predict(self.scaler_.transform(X))
        # order clusters by mean trailing 20-day S&P 500 volatility
        vol = df["spx_vol20"].to_numpy()
        means = [vol[raw == c].mean() for c in range(self.n_states)]
        order = np.argsort(means)
        self.relabel_ = np.empty(self.n_states, dtype=int)
        self.relabel_[order] = np.arange(self.n_states)
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        raw = self.kmeans_.predict(self.scaler_.transform(df[STATE_FEATURES].to_numpy()))
        return pd.Series(self.relabel_[raw], index=df.index, name="state")

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Model inputs: a binary high-volatility flag for K=2, or one-hot
        indicators for states 1..K-1 (state 0 is the reference) for K>2."""
        s = self.predict(df)
        return pd.DataFrame(
            {f"state_{k}": (s == k).astype(float) for k in range(1, self.n_states)}, index=df.index
        )
