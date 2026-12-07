# Results

All losses, VaR values and pinball scores are in percentage points of the daily log loss. `alpha` is the breach probability: 0.05 for 95% VaR and 0.01 for 99% VaR.

| Folder | What it holds |
|---|---|
| `viqblend/` | ViQBlend on the original split (India test from 2020, US test from 2021): daily forecasts, scores, coverage tests and the stored model inputs used by `run_viqblend.py` |
| `evaluation/aligned/` | The matched split for both markets (train 2010–2017, validation 2018–2019, test January 2020 to 27 November 2026): components, fitted weights, ViQBlend forecasts and all benchmarks |
| `evaluation/nasdaq_holdout/` | The Nasdaq-100 / VXN check (test 2020–2025), run with weights fixed before the data were downloaded |
| `evaluation/` (top level) | Benchmark scores, pairwise comparisons, Reality Check, results by VIX regime and blend sensitivity checks on the original split |
| `baselines/` | Benchmark-only panel matched to ViQBlend's test dates, with settings and paired intervals |
| `extensions/skewt_and_nasdaq/` | Skewed-t GJR-GARCH variant and extra Nasdaq-100 benchmarks |
| `extra_checks/` | Blend weights, leave-one-out components, DM and GW tests, tuning grids, sensitivity runs |
| `reproducibility.json` | Commits of the benchmark authors' code and package versions |

The `*_audit.json` and `provenance.json` files record the inputs, settings, and checksums used for each run.
