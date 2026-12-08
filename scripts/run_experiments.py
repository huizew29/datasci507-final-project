"""Run the full study: data checks, state pilot, tuning, holdout evaluation.

Usage:
    python scripts/run_experiments.py [--data-dir data] [--out results]

Outputs (all in --out):
    sample_summary.json      sample sizes and split dates
    state_profiles.csv       K-means states on the development period
    tuning_grid.csv          M3 grid search (mean validation MAE per setting)
    cv_scores.csv            validation MAE of M0-M4 on each development fold
    forecasts_holdout.csv    target, state and every model's forecast per origin
    metrics_every5.csv       MAE / RMSE / QLIKE on the 97 disjoint origins
    metrics_daily.csv        same on all 484 daily origins
    metrics_by_state.csv     errors split by the forecast-date state
    dm_every5.csv, dm_daily.csv   Diebold-Mariano tests (MAE and QLIKE losses)
    sensitivity.csv          other sampling offsets and a three-state M4
    episodes.csv             high-volatility episodes in the holdout
    summary.json             headline numbers quoted in the report

M5 (Chronos-Bolt) forecasts are produced by scripts/run_chronos.py and merged
in here when results/m5_chronos_holdout.csv exists.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volregime.data import load_closes  # noqa: E402
from volregime.evaluation import (  # noqa: E402
    LOSSES,
    dm_table,
    dm_test,
    find_episodes,
    metrics_table,
)
from volregime.features import HORIZON, build_dataset, chronological_split, every_kth  # noqa: E402
from volregime.models import cv_scores, fit_predict, tune_gbr  # noqa: E402
from volregime.states import MarketState  # noqa: E402

PAIRS = [("M3", "M4"), ("M2", "M3"), ("M1", "M3"), ("M0", "M1"), ("M0", "M3"), ("M0", "M4")]
PAIRS_M5 = [("M0", "M5"), ("M5", "M3"), ("M5", "M4")]


def main(data_dir: str, out: str) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    # ------------------------------------------------------------ data
    closes = load_closes(data_dir)
    ds = build_dataset(closes)
    sp = chronological_split(ds)
    sample = {
        "paired_closes": len(closes),
        "first_close": f"{closes.index[0]:%Y-%m-%d}",
        "last_close": f"{closes.index[-1]:%Y-%m-%d}",
        "origins": len(ds),
    }
    for name, part in (("dev", sp.dev), ("gap", sp.gap), ("holdout", sp.holdout)):
        sample[name] = {"n": len(part), "first": f"{part.index[0]:%Y-%m-%d}", "last": f"{part.index[-1]:%Y-%m-%d}"}
    sample["target_mean_all"] = float(ds["target"].mean())
    sample["target_median_all"] = float(ds["target"].median())
    (out / "sample_summary.json").write_text(json.dumps(sample, indent=2))
    summary["sample"] = sample
    print(json.dumps(sample, indent=2))

    # ------------------------------------------------- state pilot (dev)
    ms = MarketState(2).fit(sp.dev)
    st = ms.predict(sp.dev)
    prof = sp.dev.assign(state=st).groupby("state").agg(
        origins=("target", "size"),
        spx_vol20=("spx_vol20", "mean"),
        spx_ret20_median=("spx_ret20", "median"),
        spx_mdd20_median=("spx_mdd20", "median"),
        fwd_ndx_vol=("target", "mean"),
    )
    prof["share"] = prof["origins"] / prof["origins"].sum()
    prof.to_csv(out / "state_profiles.csv")
    print("\nState profiles (development):\n", prof.round(2))

    # ------------------------------------------------------------ tuning
    best, grid = tune_gbr(sp.dev, "M3")
    grid.to_csv(out / "tuning_grid.csv", index=False)
    summary["gbr_params"] = best
    print("\nBest M3 settings:", best, "val MAE", round(grid.loc[0, "mean_val_mae"], 3))
    cvs = cv_scores(sp.dev, best)
    cvs.to_csv(out / "cv_scores.csv", index=False)
    summary["cv_mae"] = cvs.groupby("model")["mae"].mean().round(3).to_dict()
    print("CV MAE by model:", summary["cv_mae"])

    # ------------------------------------------------- holdout forecasts
    H = sp.holdout
    fc = pd.DataFrame({m: fit_predict(m, sp.dev, H, best) for m in ["M0", "M1", "M2", "M3", "M4"]})
    m5_path = out / "m5_chronos_holdout.csv"
    if m5_path.exists():
        m5 = pd.read_csv(m5_path, index_col=0, parse_dates=True)["M5"]
        fc["M5"] = m5.reindex(H.index)
        if fc["M5"].isna().any():
            raise ValueError("M5 file does not cover every holdout origin")
        fc["M5"] = fc["M5"].clip(lower=1.0)
    else:
        print(f"\n[note] {m5_path} not found: M5 (Chronos-Bolt) left out. Run scripts/run_chronos.py.")
    y = H["target"]
    state = ms.predict(H)
    pd.concat([y, state, fc], axis=1).to_csv(out / "forecasts_holdout.csv")

    models = list(fc.columns)
    pairs = PAIRS + (PAIRS_M5 if "M5" in models else [])

    e5 = every_kth(H.index, HORIZON, 0)
    met5 = metrics_table(y[e5], fc.loc[e5])
    metd = metrics_table(y, fc)
    met5.to_csv(out / "metrics_every5.csv")
    metd.to_csv(out / "metrics_daily.csv")
    print("\nHoldout, every fifth origin:\n", met5.round(3))
    print("\nHoldout, all daily origins:\n", metd.round(3))

    dm5 = dm_table(y[e5], fc.loc[e5], pairs, h=1)
    dmd = dm_table(y, fc, pairs, h=HORIZON)
    dm5.to_csv(out / "dm_every5.csv", index=False)
    dmd.to_csv(out / "dm_daily.csv", index=False)
    print("\nDM tests (every fifth):\n", dm5.round(4))

    # -------------------------------------------------- errors by state
    rows = []
    for s in (0, 1):
        idx = state.index[state == s]
        t = metrics_table(y[idx], fc.loc[idx])
        t["state"] = "higher volatility" if s == 1 else "lower volatility"
        rows.append(t.reset_index(names="model"))
    by_state = pd.concat(rows)
    by_state.to_csv(out / "metrics_by_state.csv", index=False)

    # ------------------------------------------------------ sensitivity
    sens = []
    for off in range(HORIZON):
        idx = every_kth(H.index, HORIZON, off)
        for lname, loss in LOSSES.items():
            r = dm_test(loss(y[idx], fc.loc[idx, "M3"]), loss(y[idx], fc.loc[idx, "M4"]), h=1)
            sens.append({"check": f"offset {off}", "loss": lname, "M3": loss(y[idx], fc.loc[idx, "M3"]).mean(),
                         "M4": loss(y[idx], fc.loc[idx, "M4"]).mean(), **r})
    m4k3 = fit_predict("M4", sp.dev, H, best, n_states=3)
    fc_k3 = fc.assign(M4_k3=m4k3)
    for lname, loss in LOSSES.items():
        r = dm_test(loss(y[e5], fc.loc[e5, "M3"]), loss(y[e5], m4k3[e5]), h=1)
        sens.append({"check": "three states (offset 0)", "loss": lname, "M3": loss(y[e5], fc.loc[e5, "M3"]).mean(),
                     "M4": loss(y[e5], m4k3[e5]).mean(), **r})
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "sensitivity.csv", index=False)
    print("\nSensitivity (M3 vs M4):\n", sens.round(4))
    fc_k3.to_csv(out / "forecasts_holdout_with_k3.csv")

    # ------------------------- why does M4 match M3? (diagnostics)
    diag = {}
    _, est4, cols4 = fit_predict("M4", sp.dev, H, best, return_model=True)
    imp = pd.Series(est4.feature_importances_, index=cols4)
    state_col = cols4.index("state_1")
    n_split = sum(int((t[0].tree_.feature == state_col).sum()) for t in est4.estimators_)
    n_nodes = sum(int((t[0].tree_.feature >= 0).sum()) for t in est4.estimators_)
    diag["M4_state_importance"] = float(imp["state_1"])
    diag["M4_state_splits"] = n_split
    diag["M4_total_splits"] = n_nodes
    diag["M4_importance"] = imp.round(4).to_dict()
    diag["M4_vs_M3_max_abs_diff"] = float((fc["M4"] - fc["M3"]).abs().max())
    diag["M4_vs_M3_origins_differ"] = int(((fc["M4"] - fc["M3"]).abs() > 0.01).sum())
    # state vs. the continuous S&P 500 features: rank correlation on the holdout
    diag["corr_state_spx_vol20"] = float(np.corrcoef(state, H["spx_vol20"])[0, 1])
    # supplementary: the state without the continuous S&P 500 features
    fc_sup = pd.DataFrame({"M2": fc["M2"], "M2S": fit_predict("M2S", sp.dev, H, best)})
    # supplementary: a more flexible booster where the label could matter more
    flex = {"max_depth": 4, "learning_rate": 0.1, "n_estimators": 300}
    fc_sup["M3_flex"] = fit_predict("M3", sp.dev, H, flex)
    fc_sup["M4_flex"] = fit_predict("M4", sp.dev, H, flex)
    sup_rows = []
    for a, b in [("M2", "M2S"), ("M3_flex", "M4_flex")]:
        for lname, loss in LOSSES.items():
            r = dm_test(loss(y[e5], fc_sup.loc[e5, a]), loss(y[e5], fc_sup.loc[e5, b]), h=1)
            sup_rows.append({"check": f"{a} vs {b}", "loss": lname, "M3": loss(y[e5], fc_sup.loc[e5, a]).mean(),
                             "M4": loss(y[e5], fc_sup.loc[e5, b]).mean(), **r})
    sens = pd.concat([sens, pd.DataFrame(sup_rows)], ignore_index=True)
    sens.to_csv(out / "sensitivity.csv", index=False)
    fc_sup.to_csv(out / "forecasts_supplementary.csv")
    summary["diagnostics"] = diag
    print("\nDiagnostics:", json.dumps(diag, indent=1))
    print(pd.DataFrame(sup_rows).round(4))

    # ---------------------------------------- high-volatility episodes
    thr = float(sp.dev["target"].quantile(0.90))
    eps = find_episodes(y, thr)
    ep_rows = []
    in_ep = pd.Series(False, index=H.index)
    for i, (a, b) in enumerate(eps, start=1):
        idx = H.loc[a:b].index
        in_ep[idx] = True
        row = {"episode": i, "first": f"{a:%Y-%m-%d}", "last": f"{b:%Y-%m-%d}", "origins": len(idx),
               "mean_target": y[idx].mean(), "max_target": y[idx].max()}
        for m in models:
            row[f"MAE_{m}"] = np.abs(y[idx] - fc.loc[idx, m]).mean()
            row[f"QLIKE_{m}"] = LOSSES["QLIKE"](y[idx], fc.loc[idx, m]).mean()
        ep_rows.append(row)
    ep = pd.DataFrame(ep_rows)
    ep.to_csv(out / "episodes.csv", index=False)
    print(f"\nEpisodes (target >= dev 90th percentile = {thr:.1f}%):\n", ep.round(2))

    # share of total loss and of the M3-M4 difference that falls in episodes
    ep_share = {}
    for lname, loss in LOSSES.items():
        tot = {m: loss(y, fc[m]) for m in models}
        ep_share[lname] = {
            m: float(tot[m][in_ep.to_numpy()].sum() / tot[m].sum()) for m in models
        }
        d = tot["M3"] - tot["M4"]
        ep_share[lname]["M3_minus_M4_in_episodes"] = float(d[in_ep.to_numpy()].sum() / len(d))
        ep_share[lname]["M3_minus_M4_outside"] = float(d[~in_ep.to_numpy()].sum() / len(d))
        calm = ~in_ep
        ep_share[lname]["calm_metrics"] = {m: float(tot[m][calm.to_numpy()].mean()) for m in models}
    summary["episodes"] = {"threshold": thr, "n_episodes": len(eps), "origins_in_episodes": int(in_ep.sum()),
                           "loss_share": ep_share}

    summary["metrics_every5"] = met5.round(4).to_dict(orient="index")
    summary["metrics_daily"] = metd.round(4).to_dict(orient="index")
    summary["dm_every5"] = dm5.round(4).to_dict(orient="records")
    summary["dm_daily"] = dmd.round(4).to_dict(orient="records")
    summary["holdout_state_counts"] = state.value_counts().sort_index().to_dict()
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nWrote results to {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.data_dir, a.out)
