# Do S&P 500 Market-State Labels Improve Five-Day Nasdaq-100 Volatility Forecasts?

DATASCI 507 final project (University of Michigan), Huize Wang.

The project asks whether a K-means market-state label built from S&P 500
conditions lowers out-of-sample errors of five-trading-day Nasdaq-100
realized-volatility forecasts. The test adds the label to one gradient-boosting
specification (M4) while holding the algorithm, the tuned settings and the
continuous inputs fixed (M3). A zero-shot Chronos-Bolt model from the Hugging
Face Hub (M5) is the pretrained benchmark.

The report is in [`report/DATASCI507_final_report.pdf`](report/DATASCI507_final_report.pdf) (IEEE conference format; LaTeX source `report/main.tex`).

## Study design

| Item | Choice |
|---|---|
| Data | FRED daily closes, `NASDAQ100` and `SP500`, paired on common dates 2016-11-25 to 2026-11-19 (2,510 closes) |
| Target | annualized RMS of the next five Nasdaq-100 daily log returns, `100*sqrt(252/5*sum r^2)` |
| Origins | 2,445 = development 1,956 (2017-02-23 to 2024-11-29), gap 5, holdout 484 (2024-12-09 to 2026-11-12) |
| Validation | five expanding-window folds with a five-session gap (`TimeSeriesSplit(gap=5)`); every fold and the holdout boundary are checked so the last training label ends before the first test origin |
| States | K=2 K-means on standardized S&P 500 trailing 5/20-day volatility, 20-day return and 20-day drawdown, fitted on training origins only and ordered by mean 20-day volatility |
| Primary metrics | MAE and QLIKE (co-primary) on the 97 holdout origins with disjoint targets (every fifth origin), Diebold-Mariano tests with the Harvey-Leybourne-Newbold correction |
| Secondary | RMSE, all 484 daily origins (DM with lag 4), errors by state, other sampling offsets, a three-state run, high-volatility episodes, stress-period case studies (2020, 2022, April 2025) |

| Model | Inputs |
|---|---|
| M0 Persistence | trailing 20-day Nasdaq-100 volatility |
| M1 Linear regression | Nasdaq-100 + S&P 500 features |
| M2 Gradient boosting | Nasdaq-100 features (trailing 5/20/60-day vol, 5/20-day return, 20-day drawdown) |
| M3 Gradient boosting | M2 inputs + S&P 500 features |
| M4 Gradient boosting | M3 inputs + K-means S&P 500 state |
| M5 Chronos-Bolt mini (zero-shot) | latest 252 values of trailing 5-day Nasdaq-100 volatility, median 5 steps ahead |

Gradient-boosting depth, learning rate and number of trees are tuned once on
M3's mean validation MAE and reused for M2-M4.

## Repository layout

```
src/volregime/
  data.py          read FRED csv files, drop blank closes, join on common dates
  features.py      predictors, five-day target, chronological split, leakage check
  states.py        K-means market states (fit on training rows only)
  models.py        M0-M4, expanding-window folds, grid search
  evaluation.py    MAE/RMSE/QLIKE, Diebold-Mariano test, episode detection
scripts/
  download_data.py fetch NASDAQ100.csv and SP500.csv from FRED into data/
  run_experiments.py   the full study; writes csv/json files to results/
  run_chronos.py   M5 forecasts with amazon/chronos-bolt-mini (Hugging Face)
  make_figures.py  figures in results/figures/
  make_tables.py   LaTeX tables in report/generated/
  case_studies.py  stress-period case studies (2020, 2022 out-of-fold; April 2025 holdout)
tests/             pytest checks on synthetic data (alignment, target, leakage)
results/           outputs of the run reported in the paper
report/            LaTeX source (IEEEtran) and PDF
```

## Reproducing the results

Python 3.12 or newer (tested with 3.13; the pinned NumPy and SciPy versions
have no Python 3.11 wheels). Everything runs on a laptop CPU.

```bash
pip install -r requirements.txt
python scripts/download_data.py          # or put the two FRED csv files in data/
python -m pytest -q                      # checks on synthetic data
pip install -r requirements-chronos.txt  # torch + chronos-forecasting
python scripts/run_chronos.py            # M5, ~1-3 min, downloads ~85 MB of weights
python scripts/run_experiments.py        # M0-M4, tuning, tests (~2 min)
python scripts/make_figures.py
python scripts/make_tables.py
python scripts/case_studies.py           # optional: run_chronos.py --all first to add M5 to 2020/2022
cd report && pdflatex -jobname=DATASCI507_final_report main.tex && pdflatex -jobname=DATASCI507_final_report main.tex
```

`run_experiments.py` merges `results/m5_chronos_holdout.csv` when it exists, so
run `run_chronos.py` first if you want M5 in the tables.

**Data note.** FRED serves only the most recent ten years of daily S&P 500
values, and the index series are copyrighted, so the raw files are not
committed. The files used for the report were downloaded on 2026-11-23, and the
code trims both to 2016-11-25 .. 2026-11-19. FRED's ten-year window rolls
forward every day, so an S&P 500 file downloaded later no longer contains the
first sessions of that sample. The scripts still run on such a file: the
holdout (2024-12-09 to 2026-11-12) is unchanged, but the development set is
shorter at its start, so the numbers can differ from the reported ones. The
outputs of the reported run are kept in `results/`. Only if your files do not
cover the holdout do you need to change `SAMPLE_START`/`SAMPLE_END` in
`src/volregime/data.py` and the holdout start in
`features.chronological_split`.

**Figures.** The files in `results/figures/` are numbered in the order the
scripts make them, which is not the numbering in the report:

| Report | File |
|---|---|
| Fig. 1 | `fig1_states` |
| Fig. 2 | `fig2_holdout_forecasts` |
| Fig. 3 | `fig4_cumulative_gain` |
| Fig. 4 | `fig5_case_studies` |

`fig3_metrics` (a bar chart of holdout MAE and QLIKE by model) shows the same
numbers as Table I and is not in the report.

## Use of generative AI

GenAI tools (Claude) were used to draft and debug code, propose tests, edit
the report and search for literature. All code was read and run, every
reported number is produced by the scripts above, and every reference was
checked against the publisher or an indexing record.

## Data sources

* Nasdaq, Inc., NASDAQ-100 [NASDAQ100], FRED, Federal Reserve Bank of St. Louis. https://fred.stlouisfed.org/series/NASDAQ100
* S&P Dow Jones Indices LLC, S&P 500 [SP500], FRED. https://fred.stlouisfed.org/series/SP500
* Amazon, `amazon/chronos-bolt-mini`, Hugging Face (Apache-2.0). https://huggingface.co/amazon/chronos-bolt-mini

## Headline results (holdout, 97 disjoint origins)

| Model | MAE (pp) | RMSE (pp) | QLIKE |
|---|---|---|---|
| M0 Persistence | 8.02 | 11.93 | 0.552 |
| M1 Linear | 6.66 | 9.23 | 0.428 |
| M2 GB, Nasdaq-100 | 6.58 | 9.07 | 0.406 |
| M3 GB, + S&P 500 | 6.50 | 8.99 | 0.418 |
| M4 GB, + state | 6.50 | 8.99 | 0.418 |
| M5 Chronos-Bolt (zero-shot) | 7.37 | 10.63 | 0.589 |

The tuned booster never splits on the state label, so M4 = M3 on every holdout
origin. Learned models beat persistence on MAE (M3: -19%, DM p = 0.012) but not
significantly on QLIKE; Chronos-Bolt is worse than M3 on QLIKE (p = 0.017).
Full tables: `results/`, discussion: `report/DATASCI507_final_report.pdf`.
