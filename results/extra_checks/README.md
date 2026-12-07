# Additional checks

These files are produced by `scripts/extra_checks.py` from the stored forecasts. Pinball loss is in percentage points and `alpha` is the breach probability. In the metric files, `kupiec_p` is the unconditional coverage test, `christoffersen_cc_p` is the joint conditional coverage test and `dq_p` is the dynamic quantile test. The DQ-VIX (or DQ-VXN) columns add lagged log implied volatility and a high-volatility indicator to the DQ regressors.

"Original" refers to the first split (India test from 2020, US test from 2021). "Matched" refers to the split used for both markets: train 2010–2017, validation 2018–2019, test from 2 January 2020 to 27 November 2026.

## Blend weights and components

- `exact_blend_weights.csv`: fitted weights in the order (QR, GJR, tail, experts) for each split, fit (India, US, pooled) and VaR level.
- `standalone_components.csv`: each of the four components scored on its own.
- `leave_one_out.csv`: ViQBlend with one component removed and the other weights rescaled to sum to one. Both sorted and unsorted scores are given.

## All benchmarks on the matched split

- `matched_main_28_metrics.csv`: the main benchmark set.
- `matched_all_42_metrics.csv`: the full set of forecasts, including the extra GARCH, CAViaR and implied-volatility variants.
- `matched_us_subperiod_metrics.csv`: US results for 2020 alone and for 2021–2026.
- `matched_shared_input_vix_regimes.csv` and `original_shared_input_vix_regimes.csv`: breach rates by VIX regime for the benchmarks that use VIX.

## Rebuilding the US original split

The US data on the original split were rebuilt from fresh downloads and all models were refitted.

- `fresh_us_main_28_metrics.csv`, `fresh_us_all_42_metrics.csv`: scores after the rebuild.
- `fresh_us_vs_legacy_all_42.csv`, `fresh_us_legacy_comparator_path_differences.csv`: differences from the stored forecasts. Most differences are tiny. The largest is SAOCP at 99%, where validation picked a different lifetime setting after the rebuild.
- `fresh_us_enhanced_validation_grid.csv`, `fresh_us_enhanced_forecasts.csv.gz`: tuning results and forecasts for the refitted extra benchmarks.
- `us_same_dates_matched_vs_*.csv`: matched-split and original-split forecasts compared over the same US test dates.

## Forecast comparison tests

- `original_dm_gw.csv`, `matched_dm_gw.csv`: Diebold–Mariano z statistics (HAC) and Giacomini–White chi-square statistics (3 degrees of freedom) for ViQBlend loss minus each benchmark's loss. Negative differences favour ViQBlend. A statistic is missing when the loss difference has zero variance.

## Tuning grids

- `tuning_grids_additional_models.csv`: every validation setting tried for the extra benchmarks.
- `tuning_selected_additional_models.csv`: the chosen setting for each market, split and VaR level. Benchmarks with a fixed specification are marked as such.

## Sensitivity runs

- `sensitivity_test_scores.csv`: ViQBlend with changes to the expert-scoring rule, how the rank centre and loss scale are updated, and the pulse experts.
- `sensitivity_scale_only.csv`: the same, but only the loss scale is updated and the rank centre is held fixed.

## Nasdaq-100

- `nasdaq_all_metrics.csv`: ViQBlend and the benchmarks on the Nasdaq-100 test (2020–2025, 1,508 sessions).
- `nasdaq_metrics_with_shared_input.csv`: the same with four extra VXN-based benchmarks (GJR-ECI, GJR-IV-ECI, GJR-IV-LQT and IV-CAViaR) and DQ-VXN p-values. These four benchmarks were added after the Nasdaq test had been run once; their settings were chosen on S&P 500 validation dates (`nasdaq_shared_input_settings.csv`).
- `nasdaq_shared_input_forecasts.csv.gz`: their daily forecasts.

## Re-running

From the repository root, with the pinned environment:

```bash
python scripts/extra_checks.py --refit-enhanced
```

Without `--refit-enhanced` the script rescores the stored forecasts and skips the slow refits.
