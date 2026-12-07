# ViQBlend

Code and results for **ViQBlend**, a method for forecasting tomorrow's value at risk (VaR) for an equity index.

VaR answers one question: how large a one-day loss is still plausible? A 99% VaR of 2.1% means the index should lose more than 2.1% on only about one day in a hundred. ViQBlend makes this forecast by averaging four simpler forecasts:

| Component | What it does |
|---|---|
| Quantile regression | Regresses daily losses on yesterday's implied volatility (log VIX) and the volatility of the last 21 returns |
| GJR-GARCH | A Student-t GARCH model in which falls raise volatility more than rises |
| Empirical tail | Rescales past losses by a mix of GARCH and implied volatility and reads off their upper quantile |
| Adaptive experts | 39 simple correction rules that adjust a GARCH forecast after each day, weighted by how well each has done recently |

The four forecasts are averaged with equal weights. The 95% and 99% forecasts are then put in order so that the 99% VaR is never below the 95% VaR. Every forecast uses only data available at the previous day's close.

We test ViQBlend on the NIFTY 50 with India VIX and the S&P 500 with Cboe VIX (test period January 2020 to 27 November 2026), and on the Nasdaq-100 with Cboe VXN as an external check (2020 to 2025). It is compared with 36 benchmarks, from plain GARCH models to recent online conformal prediction methods.

## Repository layout

```
viqblend.py               the ViQBlend model (empirical tail, blending, ordering)
viqblend_experts.py       the 39 adaptive experts
causal_forecasts.py       GARCH, GJR-GARCH and quantile regression, refitted every 21 sessions
baseline_adapters.py      wrappers that run the online calibration benchmarks on our data
experiment_metrics.py     pinball loss, coverage tests (Kupiec, Christoffersen, DQ), block bootstrap
run_viqblend.py           replays ViQBlend on the stored inputs

scripts/                  data download, data preparation and evaluation scripts
scripts/baseline_engine/  runner for the online calibration benchmarks
tests/                    unit tests
data/                     prepared data, source manifests and checksums
docs/                     method notes and the Nasdaq-100 test protocol
results/                  stored forecasts and scores (see results/README.md)
```

## Installation

The results were produced with Python 3.12 and the exact package versions in `requirements.txt`. Newer versions of numpy or pandas can change results in the last decimal places, so please use the pinned versions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c SHA256SUMS        # checks that the stored files are unchanged
```

The online calibration benchmarks use code published by the authors of those methods. Download it once with:

```bash
python scripts/fetch_baseline_sources.py
```

This fetches the exact commits listed in `results/reproducibility.json` into `external/`.

## Running the code

**1. Run the tests**

```bash
python -m pytest -q
```

**2. Replay ViQBlend on the stored inputs** (a few minutes)

```bash
python run_viqblend.py output/replay
```

This writes the daily forecasts, scores and coverage tests to `output/replay/`.

The India replay covers a longer history than `results/viqblend/daily_forecasts.csv`, and its scores differ from the archived India scores.

**3. Refit everything on the matched split** (the main results; this takes several hours)

Both markets use training 2010–2017, validation 2018–2019 and testing from January 2020. In the code this split is called `aligned`.

The stored outputs of these steps are in `results/evaluation/aligned/`.

```bash
python scripts/run_splits.py aligned output/matched
python scripts/refit_baselines.py output/matched/processed output/baselines
python scripts/evaluate_benchmarks.py output/benchmarks --aligned output/matched \
    --legacy output/baselines/baseline_panel.csv.gz
python scripts/run_skewt.py output/skewt
```

**4. External check on the Nasdaq-100**

Place the two data files listed in `data/sources/nasdaq_manifest.json` in `data/sources/`, then run:

```bash
python scripts/run_nasdaq_check.py --output output/nasdaq
```

**5. Additional checks**

`scripts/extra_checks.py` computes the fitted blend weights, the leave-one-out component analysis, Diebold–Mariano and Giacomini–White tests and the tuning grids. Its outputs are stored in `results/extra_checks/`.

## Data

All data come from public sources:

| Series | Source |
|---|---|
| NIFTY 50 and India VIX | NSE Indices historical data; NSE historical India VIX |
| S&P 500 | FRED series SP500, extended before December 2016 with Cboe SPX history |
| Cboe VIX and VXN | Cboe historical data |
| Nasdaq-100 | FRED series NASDAQ100 |

`scripts/download_data.py`, `scripts/download_nse_gaps.py` and `scripts/recover_training_vix.py` download the raw files, and `scripts/prepare_data.py` builds the prepared series. Fresh downloads can differ slightly from the files we used, so each file we used is recorded with its download time and SHA-256 checksum in the manifests under `data/`.

The index data remain the property of their providers. Please check each provider's terms before reusing them.

## Notes

- `docs/methods.md` explains how each benchmark was adapted to one-day VaR and how the coverage tests are defined.
- `docs/nasdaq_protocol.md` records the Nasdaq-100 evaluation protocol and the fixed settings used in the test.

## Contact

Sajjan Singh, Indian Institute of Science Education and Research Bhopal, sajjan25@iiserb.ac.in
