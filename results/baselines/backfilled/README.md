# Matched baseline results with the India VIX backfill

The 16 comparisons per market and VaR level cover B1–B8, R1–R4, TWC and RWC, Student-t GJR-GARCH, and Student-t GJR-GARCH with scalar R2 feedback. We reran the India methods on the extended VIX history and selected settings using only their validation scores. The matched R4 result comes from the same independently refitted path used by ViQBlend. GARCH and GJR-GARCH reuse the frozen fit schedules because index returns were unchanged. US comparisons use the matching unchanged original archive paths, plus both GJR controls.

The test dates and realised losses are unchanged. ViQBlend kept its fixed weights and only recalculated its India starting constants on the longer warm-up.

- [Leader summary](leaders.csv) and [full coverage and scores](main_metrics.csv)
- [Paired intervals for 10, 20 and 40 sessions](paired_intervals.csv)
- [Daily forecast paths](daily_paths.csv.gz) and [India baseline settings](India_baseline_settings.json)
- [India validation grid](India_validation_grid.csv) and [provenance](provenance.json)

The saved panel can be rescored by running `scripts/verify_viqblend.py`. With the full forecast archive and the benchmark authors' code available (`scripts/fetch_baseline_sources.py`), replay each India level using `scripts/refit_india_baselines.py <run-directory> 0.05` and `scripts/refit_india_baselines.py <run-directory> 0.01`. After both finish, use `scripts/score_backfilled_baselines.py <run-directory> <new-output>`. B1, the sequential quantile random forest, and B3, the PID scorecaster, account for most of the runtime.
