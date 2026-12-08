"""M5: zero-shot Chronos-Bolt forecasts from the Hugging Face Hub.

At each holdout origin t the model receives the latest 252 values of the
trailing five-day Nasdaq-100 volatility (ndx_vol5, through t) and forecasts
five sessions ahead. The trailing five-day value at t+5 equals the target, so
the median forecast at step 5 is the M5 prediction. No fine-tuning.

Usage:
    pip install -r requirements-chronos.txt
    python scripts/run_chronos.py [--data-dir data] [--out results] [--model amazon/chronos-bolt-mini]

Writes results/m5_chronos_holdout.csv (columns: date, M5). With --all it
forecasts every origin that has 252 context values and writes
results/m5_chronos_all.csv, used for the development-period case studies. Runs on a laptop
CPU in a few minutes; the first run downloads the model weights (~85 MB).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volregime.data import load_closes, log_returns  # noqa: E402
from volregime.features import HORIZON, build_dataset, chronological_split, trailing_vol  # noqa: E402

CONTEXT = 252


def main(data_dir: str, out: str, model_id: str, batch_size: int, all_origins: bool = False) -> None:
    import torch
    from chronos import BaseChronosPipeline

    closes = load_closes(data_dir)
    ds = build_dataset(closes)
    holdout = chronological_split(ds).holdout
    # the full trailing five-day volatility series (including dates before the
    # 60-return lookback) so every origin has a 252-value history
    vol5 = trailing_vol(log_returns(closes)["ndx"], 5).dropna()

    if all_origins:
        # every origin with a full 252-value context (development origins are
        # used only for the case studies; M5 has no fitted parameters)
        first_ok = vol5.index[CONTEXT - 1]
        holdout = ds.loc[first_ok:]
    contexts = []
    for t in holdout.index:
        hist = vol5.loc[:t].to_numpy()[-CONTEXT:]
        if len(hist) < CONTEXT:
            raise ValueError(f"only {len(hist)} context values at {t:%Y-%m-%d}")
        contexts.append(torch.tensor(hist, dtype=torch.float32))

    pipe = BaseChronosPipeline.from_pretrained(model_id, device_map="cpu")
    preds = []
    t0 = time.time()
    for i in range(0, len(contexts), batch_size):
        q, _ = pipe.predict_quantiles(contexts[i : i + batch_size], prediction_length=HORIZON, quantile_levels=[0.5])
        preds.append(q[:, HORIZON - 1, 0].float().cpu().numpy())  # median at step 5
    m5 = pd.Series(np.concatenate(preds), index=holdout.index, name="M5")
    print(f"{len(m5)} forecasts in {time.time() - t0:.1f}s; mean {m5.mean():.2f}")

    Path(out).mkdir(parents=True, exist_ok=True)
    name = "m5_chronos_all.csv" if all_origins else "m5_chronos_holdout.csv"
    m5.rename_axis("date").to_frame().to_csv(Path(out) / name)
    print(f"Wrote {Path(out) / name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", default="amazon/chronos-bolt-mini")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--all", action="store_true",
                    help="forecast every origin with 252 context values (for scripts/case_studies.py); "
                         "writes results/m5_chronos_all.csv")
    a = ap.parse_args()
    main(a.data_dir, a.out, a.model, a.batch_size, a.all)
