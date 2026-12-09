"""High-volatility case studies: March 2020, the 2022 sell-off and April 2025.

The two development-period windows use *out-of-fold* forecasts: each origin
is forecast by models fitted only on the earlier part of its expanding-window
fold (with the five-session gap), using the settings tuned for the main
study. They are therefore genuine out-of-sample forecasts, but from the
development period, not the holdout. The April 2025 window uses the holdout
forecasts. M5 is included where results/m5_chronos_all.csv (from
`python scripts/run_chronos.py --all`) or the holdout file covers the window.

Usage:
    python scripts/case_studies.py [--data-dir data] [--results results]

Writes results/case_study_forecasts.csv, results/case_studies.csv,
results/figures/fig5_case_studies.{pdf,png} and report/generated/tab_cases.tex.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_figures import COL2, COLORS, INK, NAMES, plt, save  # noqa: E402
from volregime.data import load_closes  # noqa: E402
from volregime.evaluation import qlike  # noqa: E402
from volregime.features import build_dataset, chronological_split  # noqa: E402
from volregime.models import cv_folds, fit_predict  # noqa: E402
from volregime.states import MarketState  # noqa: E402

WINDOWS = [
    ("COVID-19 crash", "2020-02-03", "2020-05-29", "development (out-of-fold)"),
    ("2022 sell-off", "2022-01-03", "2022-06-30", "development (out-of-fold)"),
    ("April 2025", "2025-03-03", "2025-05-30", "holdout"),
]


def oof_forecasts(dev: pd.DataFrame, params: dict) -> pd.DataFrame:
    rows = []
    for i, (tr, va) in enumerate(cv_folds(dev), start=1):
        d = pd.DataFrame({m: fit_predict(m, tr, va, params) for m in ["M0", "M3", "M4"]})
        d["state"] = MarketState(2).fit(tr).predict(va)
        d["target"] = va["target"]
        d["fold"] = i
        rows.append(d)
    return pd.concat(rows)


def main(data_dir: str, results: str) -> None:
    res = Path(results)
    sp = chronological_split(build_dataset(load_closes(data_dir)))
    params = json.loads((res / "summary.json").read_text())["gbr_params"]

    oof = oof_forecasts(sp.dev, params)
    hold = pd.read_csv(res / "forecasts_holdout.csv", index_col=0, parse_dates=True)
    hold["fold"] = 0  # 0 = holdout
    fc = pd.concat([oof, hold[[c for c in oof.columns if c in hold.columns] + (["M5"] if "M5" in hold else [])]])
    m5_all = res / "m5_chronos_all.csv"
    if m5_all.exists():
        m5 = pd.read_csv(m5_all, index_col=0, parse_dates=True)["M5"].clip(lower=1.0)
        fc["M5"] = fc.get("M5", pd.Series(np.nan, index=fc.index)).fillna(m5.reindex(fc.index))
    fc = fc.sort_index()
    fc.to_csv(res / "case_study_forecasts.csv")

    models = [m for m in ["M0", "M3", "M4", "M5"] if m in fc.columns]
    rows = []
    for name, a, b, sample in WINDOWS:
        w = fc.loc[a:b]
        row = {"window": name, "first": a, "last": b, "sample": sample, "origins": len(w),
               "max_target": w["target"].max(), "higher_state_share": float((w["state"] == 1).mean()),
               "max_abs_M4_minus_M3": float((w["M4"] - w["M3"]).abs().max())}
        for m in models:
            if w[m].notna().all():
                row[f"MAE_{m}"] = float(np.abs(w["target"] - w[m]).mean())
                row[f"QLIKE_{m}"] = float(qlike(w["target"], w[m]).mean())
        rows.append(row)
    cs = pd.DataFrame(rows)
    cs.to_csv(res / "case_studies.csv", index=False)
    pd.set_option("display.width", 200)
    print(cs.round(3).to_string())

    # -------- figure: three panels, realized vs. M0/M3/M4/M5
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.0), sharey=False)
    for ax, (name, a, b, sample) in zip(axes, WINDOWS):
        w = fc.loc[a:b]
        hi = (w["state"] == 1).to_numpy()
        for i in range(len(w)):
            if hi[i]:
                ax.axvspan(w.index[i], w.index[min(i + 1, len(w) - 1)], color="#f47230", alpha=0.12, lw=0)
        ax.plot(w.index, w["target"], color=INK, lw=1.0, label="Realized")
        for m in models:
            if w[m].notna().all():
                ls = (0, (2, 1.5)) if m == "M4" else "-"
                ax.plot(w.index, w[m], color=COLORS[m], lw=1.0, ls=ls, label=NAMES[m])
        ax.set_title(f"{name} ({sample.split(' ')[0]})", color=INK)
        ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(interval=1 if name != "2022 sell-off" else 2))
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %y"))
    axes[0].set_ylabel("Annualized volatility (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:  # add M5 to the legend if it is drawn only in a later panel
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, ncol=len(labels), loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=0.8)
    save(fig, res / "figures", "fig5_case_studies")

    # -------- LaTeX table
    out = Path("report/generated")
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[t]", "\\centering",
        "\\caption{Case studies: MAE (pp) / QLIKE over each window. 2020 and 2022 use out-of-fold "
        "development forecasts; 2025 uses holdout forecasts. Hi.\\ = share of origins in the "
        "higher-volatility state.}",
        "\\label{tab:cases}", "\\setlength{\\tabcolsep}{1.6pt}",
        "\\begin{tabular}{l r r " + " ".join(["c"] * len(models)) + "}", "\\hline",
        "Window & $n$ & Hi. & " + " & ".join(models) + "\\\\", "\\hline",
    ]
    for r in rows:
        cells = []
        for m in models:
            cells.append(f"{r[f'MAE_{m}']:.1f} / {r[f'QLIKE_{m}']:.2f}" if f"MAE_{m}" in r and not
                         pd.isna(r.get(f"MAE_{m}")) else "--")
        lines.append(f"{r['window']} & {r['origins']} & {100 * r['higher_state_share']:.0f}\\% & " + " & ".join(cells) + "\\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    (out / "tab_cases.tex").write_text("\n".join(lines))
    print("Wrote case-study csv, figure and table.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    main(a.data_dir, a.results)
