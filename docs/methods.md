# Method notes

This file explains the choices behind the code: how the forecasts are timed, how each benchmark was adapted to one-day VaR, and how the tests are defined. For how to run things, see the [README](../README.md).

## Timing and refits

- The target is the upper quantile of the daily percentage log loss, `-100 * log(P_t / P_{t-1})`.
- Every forecast for day t uses only information up to the close of day t-1.
- GARCH, GJR-GARCH and the direct quantile regression are refitted on all past data every 21 sessions, starting once 504 past returns are available. Between refits, the GARCH variance is updated each day with the latest return and the parameters are held fixed. The mean equation is a constant. Student-t innovations are scaled to unit variance.
- Online methods update their state only after the day's forecast has been recorded.
- Tuning settings are chosen by mean pinball loss on the validation years only. The chosen setting is then run once from the start of the warm-up through validation and test, without resetting its state. Test data are never used to choose anything.

## Benchmark labels

The result files use short labels:

| Label | Meaning |
|---|---|
| R1 | Student-t GARCH(1,1) |
| R2 | R1 with a scalar correction that moves up after a breach and down otherwise, rate chosen on validation |
| R3 | The same kind of correction, driven by a realised-volatility signal |
| R4 | Direct quantile regression of the loss on log VIX and 21-day realised volatility |
| TWC | Trailing empirical quantile of standardised GARCH errors |
| RWC | The same with exponentially decaying weights over 252 sessions (decay 0.97, 0.99 or 0.995) |
| B1–B8 | The eight online calibration methods described below |

`scripts/baseline_engine/M1_VTAG_calibration.py` contains the GARCH calibration code shared by R2, R3 and the B methods. The name of the file is historical.

## How the online calibration methods were adapted

All eight methods work on the same input: the signed standardised GARCH error `(loss - GARCH VaR) / sigma`. Each method then forecasts an upper quantile of that error, which is turned back into a VaR. We use the authors' own code where it exists (commits listed in `results/reproducibility.json`, fetched by `scripts/fetch_baseline_sources.py`). These are adaptations to a one-sided VaR problem, so they should not be read as reproductions of each paper's original results.

- **B1 SPCI.** Quantile random forest on lagged errors (10 trees, depth 2 or 4, 5 or 10 lags, 252-session history, refitted daily). Only the upper quantile is used, and the shared GARCH replaces the original bootstrap point forecast. The scikit-learn option `mse` is written as `squared_error`, its current name.
- **B2 SAOCP.** The authors' expert losses, lifetimes and coin-betting weights are kept. The method expects non-negative scores, so 5 is added to each signed error before it goes in and subtracted afterwards. Scale is tuned over {2, 5, 10} and lifetime over {4, 8}.
- **B3 Conformal PID.** The authors' proportional and integral updates with the Theta scorecaster. Learning rate {0.01, 0.05, 0.1}, KI {1, 10}, Csat = 5, lookback 100. The original code feeds the scorecaster one extra lag of data; we keep that.
- **B4 DtACI.** A port of the authors' R code (eight learning rates from 0.001 to 0.128). It runs on empirical ranks of the errors. Window {126, 252, 504} and mixing {0.001, 0.01} are tuned. The final level is clipped so it maps to a finite quantile, so the finite-sample guarantee no longer applies.
- **B5 ECI.** The authors' code with one-sided alpha. Learning rate {0.01, 0.05, 0.1, 0.5}, lookback {100, 252}.
- **B6 CPTC.** The authors' state-based calibration with one-sided upper thresholds. The original uses REDSDS states; here the states come from a three-component Gaussian mixture on lagged log VIX and log realised volatility, fitted on the warm-up only and then frozen. Gamma {0.005, 0.01, 0.025, 0.05}. This is the largest change from the original method.
- **B7 Conformal prediction via online optimisation** (Areces et al., ICML 2025). The `conformalopt` linear quantile tracker without a scorecaster. Rate {0.001, 0.01, 0.05, 0.1}, order {1, 2}. Settings are chosen by pinball loss on validation, not with the package's own tuning.
- **B8 COP.** The authors' code with one-sided alpha. Lookback {100, 252}, rate {0.01, 0.05, 0.1, 0.5}.

`results/DtACI_author_example.csv` holds a check run of the authors' DtACI example code.

## Data gaps

India VIX history before 2018 has gaps. `scripts/recover_training_vix.py` recovered official NSE daily files from May 2014 to 2017; each file's address and checksum are in `data/reports/nse_gap_sources.json`. Some earlier dates are still missing and are not filled in. Methods that need a lagged VIX start when the series becomes continuous; this affects only the warm-up, not the test dates.

## Tests and scores

- **Pinball loss:** `(1 - alpha)(loss - VaR)` on a breach and `alpha(VaR - loss)` otherwise, where alpha is 0.05 or 0.01.
- **Coverage interval:** exact Clopper–Pearson interval for the breach rate.
- **Kupiec (UC)** and **Christoffersen (CC)** likelihood-ratio tests with chi-square reference distributions.
- **DQ test:** regresses the centred breach indicator on a constant, the VaR forecast and four lagged breach indicators. **DQ-VIX** also includes lagged log VIX and an indicator for high VIX. A test that cannot be computed (for example, no breaches) is reported as missing.
- **Paired comparisons:** moving-block bootstrap of daily loss differences, 2,000 resamples, seed 20261201, block length 20 (10 and 40 as checks). Negative differences favour ViQBlend. When stress periods are removed, each remaining segment is resampled separately so that blocks never cross a gap.
- **Diebold–Mariano and Giacomini–White** tests use HAC standard errors. White's Reality Check, Hansen's SPA test and the Model Confidence Set use the `arch` package.

Run times in the result files are wall-clock times on a shared machine and are only a rough guide.

## Numerical reproducibility

The stored forecasts were produced with the pinned versions in `requirements.txt`. Refitting GARCH models with other versions of numpy, scipy or arch can change results slightly, and a small change can then flip a few online updates. For this reason the fitted parameter schedules are stored, and `run_viqblend.py` rebuilds the forecasts from them and checks that they match the stored files.
