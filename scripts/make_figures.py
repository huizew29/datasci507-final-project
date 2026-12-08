"""Figures for the report, read from the csv files run_experiments.py wrote.

Usage:
    python scripts/make_figures.py [--data-dir data] [--results results]

Writes PDF and PNG versions to results/figures/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volregime.data import load_closes  # noqa: E402
from volregime.evaluation import abs_error, qlike  # noqa: E402
from volregime.features import build_dataset, chronological_split, every_kth  # noqa: E402
from volregime.states import MarketState  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"Realized": INK, "M0": "#9c9c9c", "M1": "#6a4ce2", "M2": "#008a17",
          "M3": "#257de0", "M4": "#f47230", "M5": "#00b894"}
NAMES = {"M0": "M0 Persistence", "M1": "M1 Linear", "M2": "M2 GB (NDX)", "M3": "M3 GB (+SPX)",
         "M4": "M4 GB (+state)", "M5": "M5 Chronos-Bolt"}
COL1, COL2 = 3.45, 7.0  # IEEE single / double column widths (inches)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0, "legend.frameon": False,
    "savefig.dpi": 300, "pdf.fonttype": 42,
})


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def shade_spans(ax, mask: pd.Series, color, alpha, label=None):
    """Shade contiguous True runs of a date-indexed boolean mask."""
    m = mask.to_numpy()
    idx = mask.index
    i, first = 0, True
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            ax.axvspan(idx[i], idx[min(j + 1, len(m) - 1)], color=color, alpha=alpha, lw=0,
                       label=label if first else None)
            first = False
            i = j + 1
        else:
            i += 1


def fig_states(dev: pd.DataFrame, out: Path):
    """Development-period S&P 500 states in the two most telling features."""
    s = MarketState(2).fit(dev).predict(dev)
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    for k, (lab, c) in enumerate([("Lower volatility", "#257de0"), ("Higher volatility", "#f47230")]):
        d = dev[s == k]
        ax.scatter(d["spx_vol20"], d["spx_ret20"], s=6, color=c, alpha=0.55, lw=0,
                   label=f"{lab} (n={len(d):,})")
    ax.set_xlabel("Trailing 20-day S&P 500 volatility (%)")
    ax.set_ylabel("20-day S&P 500 return (%)")
    ax.legend(loc="best", markerscale=2, handletextpad=0.2)
    save(fig, out, "fig1_states")


def fig_timeseries(fc: pd.DataFrame, episodes: pd.DataFrame, out: Path, models):
    fig, ax = plt.subplots(figsize=(COL2, 2.3))
    shade_spans(ax, fc["state"] == 1, "#f47230", 0.12, "Higher-volatility state")
    ax.plot(fc.index, fc["target"], color=INK, lw=0.9, label="Realized 5-day volatility")
    for m in models:
        ax.plot(fc.index, fc[m], color=COLORS[m], lw=1.1 if m == "M4" else 0.9, label=NAMES[m])
    ax.set_ylabel("Annualized volatility (%)")
    ax.set_xlim(fc.index[0], fc.index[-1])
    ax.legend(ncol=len(models) + 2, loc="upper center", bbox_to_anchor=(0.5, 1.16), columnspacing=1.0)
    save(fig, out, "fig2_holdout_forecasts")


def fig_metrics(met: pd.DataFrame, out: Path):
    models = list(met.index)
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.9))
    for ax, metric in zip(axes, ["MAE", "QLIKE"]):
        v = met[metric]
        ax.barh(range(len(models)), v, color=[COLORS[m] for m in models], height=0.65)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models if metric == "MAE" else [])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        for i, x in enumerate(v):
            ax.text(x, i, f" {x:.2f}" if metric == "MAE" else f" {x:.3f}", va="center", fontsize=6.5, color=INK)
        ax.set_xlim(0, v.max() * 1.32)
        ax.set_title(f"{metric}" + (" (pp)" if metric == "MAE" else ""), color=INK)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig3_metrics")


def fig_cumdiff(fc: pd.DataFrame, in_ep: pd.Series, out: Path, models):
    """Cumulative loss reduction relative to persistence (M0) over the daily holdout."""
    fig, axes = plt.subplots(2, 1, figsize=(COL1, 2.9), sharex=True)
    for ax, (lname, loss) in zip(axes, [("MAE", abs_error), ("QLIKE", qlike)]):
        shade_spans(ax, in_ep, INK2, 0.15, "High-volatility episode" if lname == "MAE" else None)
        base = loss(fc["target"], fc["M0"])
        for m in models:
            d = np.cumsum(base - loss(fc["target"], fc[m]))
            ax.plot(fc.index, d, color=COLORS[m], lw=1.1, label=NAMES[m] + (" (= M3)" if m == "M4" else ""))
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_ylabel(f"Cum. {lname} gain\nover M0")
    axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.3, columnspacing=0.8)
    fig.autofmt_xdate()
    fig.tight_layout(h_pad=0.3)
    save(fig, out, "fig4_cumulative_gain")


def main(data_dir: str, results: str):
    res = Path(results)
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    sp = chronological_split(build_dataset(load_closes(data_dir)))
    fc = pd.read_csv(res / "forecasts_holdout.csv", index_col=0, parse_dates=True)
    models = [m for m in ["M0", "M1", "M2", "M3", "M4", "M5"] if m in fc.columns]
    met = pd.read_csv(res / "metrics_every5.csv", index_col=0)
    ep = pd.read_csv(res / "episodes.csv", parse_dates=["first", "last"])
    in_ep = pd.Series(False, index=fc.index)
    for _, r in ep.iterrows():
        in_ep[r["first"]:r["last"]] = True

    fig_states(sp.dev, out)
    fig_timeseries(fc, ep, out, [m for m in ["M0", "M4", "M5"] if m in models])
    fig_metrics(met, out)
    fig_cumdiff(fc, in_ep, out, [m for m in ["M1", "M4", "M5"] if m in models])
    print(f"Figures written to {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    main(a.data_dir, a.results)
