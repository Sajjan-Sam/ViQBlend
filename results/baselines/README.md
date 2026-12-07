# Benchmark panel on ViQBlend's test dates

See also the [matched replay with the India VIX backfill](backfilled/README.md).

The comparison matches the issued ViQBlend forecasts to a baseline-only subset of the historical benchmark archive. Each baseline uses the same target dates and realised daily losses as the fixed blend. The India test has 1,716 sessions from 2020-01-01 and the US test has 1,483 sessions from 2021-01-04. Both end 2026-11-27. Alpha is 0.05 for 95% VaR and 0.01 for 99% VaR. Losses, VaR thresholds and pinball scores use percentage points of daily log loss.

## Baselines and settings

- B1 through B8 are the archive's one-sided signed-score adaptations of SPCI, SAOCP, Conformal PID, DtACI, ECI, CPTC, online conformal quantile tracking and COP, respectively. See `docs/methods.md` for how each was adapted.
- R1 is symmetric Student-t GARCH. R2 adds a validation-selected scalar correction. R3 calibrates with a realised-volatility pulse. R4 is direct expanding quantile regression on lagged log VIX and prior 21-session realised volatility.
- TWC is a trailing empirical score quantile. RWC applies recency weights to scores within its rolling window.
- `robustness/GJR_base/GJR_GARCH_t_base` is the asymmetric Student-t GJR-GARCH base. `robustness/R2/GJR_GARCH_t` is its scalar-calibrated variant. They use 21-session GARCH refits, and R2 is tuned locally on each validation split.
- The `main`, `original`, `retuned`, and `safety_rerun` prefixes retain the four archived versions of each of B1–B8, R1–R4, TWC, and RWC. Repeated forecast paths remain under their own archive IDs. `baseline_settings.csv` records the saved setting and provenance path per market, VaR level and archive entry. The original archive comparison included prior proposed models and their variants. Those models are omitted from this baseline panel.

## Files

- `baseline_daily_paths.csv.gz` has one wide record per market, alpha and date. The forecast columns use exact archive IDs, with ViQBlend under its historical ID `VTAG_E_final`. Shared realised loss is stored once per date and level. Thresholds preserve round-trip precision.
- `baseline_coverage_metrics.csv` contains pinball loss, breach count and rate, exact binomial interval, mean VaR, mean excess loss, coverage-test p-values and signed coverage error for every baseline in each panel. `baseline_only_main_metrics.csv` has the same measures for the fixed blend.
- `baseline_leaders.csv` gives the best baseline by mean pinball loss in each panel and the fixed blend's matched score, relative score difference and breach count. It also reports the number of distinct baseline paths at absolute tolerance 1e-10.
- `baseline_leader_intervals.csv` gives pointwise 95% paired moving-block bootstrap intervals for the four leader comparisons. Negative differences favour the fixed blend. Block sizes are 10, 20 and 40 sessions, with 2,000 resamples and seed 20261201. `baseline_only_paired_bootstrap.csv` gives the same intervals for all baseline entries.
- `provenance.json` maps archive IDs to forecast files and records SHA-256 hashes for the forecast and settings inputs.

Forecasts are scored as saved. The blend weights and the leading benchmarks were chosen after these test periods had been looked at, so the paired intervals here are descriptive and not a formal test.

Run `scripts/verify_viqblend.py` from the repository root to rescore this panel. `scripts/export_baselines_from_history.py` rebuilds it from the full forecast archive, which is not included here because of its size.

## Historical leader comparison

The 58 archive entries per panel represent 16 named methods and variants and 16–18 distinct paths per panel. The fixed blend led all four panels by mean pinball loss. The 95% paired interval included zero in each comparison at all three block lengths.

| Market | VaR | Leading baseline | Blend loss | Baseline loss | Loss reduction | Paired interval, 20 sessions | Breaches, blend / baseline |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: |
| India | 95% | GJR-GARCH | 0.120719 | 0.121429 | 0.58% | [−0.002781, 0.001313] | 96 / 97 |
| India | 99% | GJR-GARCH with R2 | 0.036910 | 0.038144 | 3.23% | [−0.003085, 0.000452] | 24 / 21 |
| US | 95% | R4 | 0.115674 | 0.116760 | 0.93% | [−0.003686, 0.001538] | 68 / 55 |
| US | 99% | GJR-GARCH | 0.035699 | 0.037033 | 3.60% | [−0.002922, 0.000594] | 16 / 25 |
