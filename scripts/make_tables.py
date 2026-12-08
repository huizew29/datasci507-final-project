"""LaTeX tables for the report, built from results/*.csv.

Usage:
    python scripts/make_tables.py [--results results] [--out report/generated]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {"M0": "M0 Persistence", "M1": "M1 Linear", "M2": "M2 GB, NDX", "M3": "M3 GB, NDX+SPX",
         "M4": "M4 GB, +state", "M5": "M5 Chronos-Bolt"}


def signed(v: float, nd: int) -> str:
    if abs(v) < 0.5 * 10**-nd:
        return f"{0:.{nd}f}"
    return f"{v:+.{nd}f}".replace("-", "$-$")


def p_fmt(p: float) -> str:
    if np.isnan(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def bold_min(col: pd.Series, fmt: str) -> list[str]:
    best = col.min()
    return [("\\textbf{" + fmt.format(v) + "}") if np.isclose(v, best) else fmt.format(v) for v in col]


def table_metrics(res: Path) -> str:
    e5 = pd.read_csv(res / "metrics_every5.csv", index_col=0)
    dd = pd.read_csv(res / "metrics_daily.csv", index_col=0)
    cols = [bold_min(e5["MAE"], "{:.2f}"), bold_min(e5["RMSE"], "{:.2f}"), bold_min(e5["QLIKE"], "{:.3f}"),
            bold_min(dd["MAE"], "{:.2f}"), bold_min(dd["QLIKE"], "{:.3f}")]
    lines = [
        "\\begin{table}[t]", "\\centering",
        f"\\caption{{Holdout errors. MAE and RMSE in percentage points of annualized volatility. "
        f"Disjoint: every fifth origin ($n={int(e5['n'].iloc[0])}$); daily: all origins ($n={int(dd['n'].iloc[0])}$). "
        "Lowest value in bold.}",
        "\\label{tab:metrics}", "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{lccc|cc}", "\\hline",
        " & \\multicolumn{3}{c|}{Disjoint origins} & \\multicolumn{2}{c}{Daily origins}\\\\",
        "Model & MAE & RMSE & QLIKE & MAE & QLIKE\\\\", "\\hline",
    ]
    for i, m in enumerate(e5.index):
        lines.append(f"{NAMES[m]} & " + " & ".join(c[i] for c in cols) + "\\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def table_dm(res: Path) -> str:
    e5 = pd.read_csv(res / "dm_every5.csv")
    dd = pd.read_csv(res / "dm_daily.csv")
    lines = [
        "\\begin{table}[t]", "\\centering",
        "\\caption{Diebold--Mariano tests. $\\bar d$ is the mean loss of the first model minus that of the "
        "second (positive favors the second); $p$ is two-sided with the Harvey--Leybourne--Newbold correction. "
        "Daily-origin tests use autocovariances up to lag 4.}",
        "\\label{tab:dm}", "\\setlength{\\tabcolsep}{3.2pt}",
        "\\begin{tabular}{lcc|cc|cc}", "\\hline",
        " & \\multicolumn{2}{c|}{MAE, disjoint} & \\multicolumn{2}{c|}{QLIKE, disjoint} & \\multicolumn{2}{c}{$p$, daily}\\\\",
        "Comparison & $\\bar d$ & $p$ & $\\bar d$ & $p$ & MAE & QLIKE\\\\", "\\hline",
    ]
    for comp in e5["comparison"].unique():
        a = e5[(e5.comparison == comp) & (e5.loss == "MAE")].iloc[0]
        q = e5[(e5.comparison == comp) & (e5.loss == "QLIKE")].iloc[0]
        da = dd[(dd.comparison == comp) & (dd.loss == "MAE")].iloc[0]
        dq = dd[(dd.comparison == comp) & (dd.loss == "QLIKE")].iloc[0]
        lines.append(f"{comp.replace(' vs ', ' vs.\\ ')} & {signed(a.mean_diff, 3)} & {p_fmt(a.p_value)} & "
                     f"{signed(q.mean_diff, 3)} & {p_fmt(q.p_value)} & {p_fmt(da.p_value)} & {p_fmt(dq.p_value)}\\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def table_subsets(res: Path) -> str:
    fc = pd.read_csv(res / "forecasts_holdout.csv", index_col=0, parse_dates=True)
    ep = pd.read_csv(res / "episodes.csv", parse_dates=["first", "last"])
    models = [m for m in ["M0", "M3", "M4", "M5"] if m in fc.columns]
    in_ep = pd.Series(False, index=fc.index)
    for _, r in ep.iterrows():
        in_ep[r["first"]:r["last"]] = True
    subsets = {
        "Lower-vol.\\ state": fc["state"] == 0,
        "Higher-vol.\\ state": fc["state"] == 1,
        "Episodes": in_ep,
        "Outside episodes": ~in_ep,
    }
    y = fc["target"]
    lines = [
        "\\begin{table}[t]", "\\centering",
        "\\caption{Daily-origin holdout errors by forecast-date state and in high-volatility episodes "
        "(origins whose realized target exceeds the development 90th percentile). MAE in pp / QLIKE.}",
        "\\label{tab:subsets}", "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l r " + " ".join(["c"] * len(models)) + "}", "\\hline",
        "Subset & $n$ & " + " & ".join(models) + "\\\\", "\\hline",
    ]
    for name, mask in subsets.items():
        cells = []
        for m in models:
            mae = np.abs(y[mask] - fc.loc[mask, m]).mean()
            r = (y[mask] / fc.loc[mask, m]) ** 2
            ql = (r - np.log(r) - 1).mean()
            cells.append(f"{mae:.1f} / {ql:.2f}")
        lines.append(f"{name} & {int(mask.sum())} & " + " & ".join(cells) + "\\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def main(results: str, out: str) -> None:
    res, out = Path(results), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_metrics.tex").write_text(table_metrics(res))
    (out / "tab_dm.tex").write_text(table_dm(res))
    (out / "tab_subsets.tex").write_text(table_subsets(res))
    print(f"Tables written to {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report/generated")
    a = ap.parse_args()
    main(a.results, a.out)
