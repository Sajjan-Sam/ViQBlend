"""Additional checks (weights, ablations, DM/GW tests, tuning grids) from stored forecasts."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from evaluate_benchmarks import (
    ALPHAS, KEYS, ROOT, add_aligned_legacy, augmented_dq, build_candidates, caviar_path,
    predictive_ability, read, student_threshold, thresholds, tracking_with_vix,
)
from blend_diagnostics import (
    RESULTS, adaptive_mix, changed_experts, expert_inputs, load_snapshot, score_pair,
    trailing_mean, variant_bank,
)
from experiment_metrics import coverage_metrics, pinball
from viqblend import implied_scale

# Benchmarks reported in the main comparison, with their display names.
BENCHMARK_NAMES = {
    "R1": "Student-$t$ GARCH",
    "GJR": "Student-$t$ GJR-GARCH",
    "R2": "GARCH + breach feedback",
    "GJR_R2": "GJR + breach feedback",
    "R4": "Direct QR (log VIX)",
    "R4_levels": "Direct QR (VIX levels)",
    "CAViaR": "CAViaR",
    "IV_CAViaR": "IV-CAViaR",
    "GJR_FHS": "GJR-FHS",
    "GJR_EVT": "GJR-EVT",
    "GJR_IV_t": "GJR-IV Student-$t$",
    "IV_t_feedback": "IV Student-$t$ + feedback",
    "TWC": "Trailing score quantile (TWC)",
    "RWC": "Recency-weighted score quantile (RWC)",
    "B1": "SPCI",
    "B2": "SAOCP",
    "B3": "Conformal PID",
    "B4": "DtACI",
    "B5": "ECI",
    "B6": "CPTC",
    "B7": "Linear quantile tracking (LQT)",
    "B8": "COP",
    "GJR_ECI": "GJR-ECI",
    "GJR_IV_ECI": "GJR-IV-ECI",
    "GJR_IV_LQT_VIX": "GJR-IV-LQT with VIX",
    "GJR_IV_COP_tuned": "GJR-IV-COP (tuned scale)",
}

EVALUATION = ROOT / "results/evaluation"
OUT = ROOT / "results/extra_checks"
META = [*KEYS, "loss", "lag_vix", "rank"]
MAIN = [*BENCHMARK_NAMES, "equal_weight", "validation_pooled"]
ALIGNED_NAMES = {"ViQBlend-equal": "equal_weight",
                 "ViQBlend-validation-pooled": "validation_pooled",
                 "ViQBlend-validation-market": "validation_market",
                 "ViQBlend-historical-weights": "ViQBlend"}
FIXED = {
    "R4_levels": {"min_history": 504, "refit": 21, "features": ["intercept", "lag_vix", "RV_21"]},
    "CAViaR": {"min_history": 504, "seed_window": 126, "refit": 21, "window": 1260,
               "persistence_profile": [.25, .5, .75, .9, .97], "features": ["intercept", "absolute_lag_loss"]},
    "GJR_IV_t": {"variance_window": 504, "variance_min_history": 126, "temperature": 10,
                 "vix_fractions": [0, .25, .5, .75, 1], "base": "Student-t GJR-GARCH"},
}
FIXED["IV_CAViaR"] = {**FIXED["CAViaR"],
                       "features": [*FIXED["CAViaR"]["features"], "lag_vix / sqrt(252)"]}


def save(frame, name):
    frame.to_csv(OUT / name, index=False, float_format="%.17g")


def wide_forecasts(daily, state):
    wide = daily.pivot(index=KEYS, columns="model_id", values="predicted_var").reset_index()
    wide.columns.name = None
    state = state[["Date", "VIX_Lag1", "VIX_Percentile_Lag1"]].rename(
        columns={"Date": "date", "VIX_Lag1": "lag_vix", "VIX_Percentile_Lag1": "rank"})
    truth = daily[[*KEYS, "loss"]].drop_duplicates()
    return wide.merge(truth, on=KEYS, validate="one_to_one").merge(state, on="date", validate="many_to_one")


def score(panel, names=None):
    names = names or [name for name in panel if name not in META]
    rows = []
    for (market, alpha), group in panel.sort_values("date").groupby(["market", "alpha"]):
        assert group.date.is_unique
        y, vix, ranks = (group[col].to_numpy() for col in ["loss", "lag_vix", "rank"])
        assert np.isfinite(vix).all() and np.all(vix > 0) and np.isfinite(ranks).all()
        for name in names:
            q = group[name].to_numpy()
            rows.append({"market": market, "alpha": alpha, "model_id": name,
                         "first": group.date.iloc[0], "last": group.date.iloc[-1],
                         **coverage_metrics(y, q, alpha), "dq_vix_p": augmented_dq(y, q, alpha, vix, ranks)})
    return pd.DataFrame(rows)


def verify_scores(actual, archived):
    columns = ["N", "violations", "quantile_loss", "kupiec_p", "christoffersen_cc_p", "dq_p", "dq_vix_p"]
    columns = [col for col in columns if col in archived]
    ordered = ["market", "alpha", "model_id"]
    np.testing.assert_allclose(actual.set_index(ordered).loc[archived.set_index(ordered).index, columns],
                               archived[columns], atol=1e-11, rtol=0)


def matched():
    panel = read(EVALUATION / "aligned/benchmark_panel.csv.gz")
    archive = read(EVALUATION / "aligned/benchmark_metrics.csv")
    verify_scores(score(panel), archive)
    panel = panel.rename(columns=ALIGNED_NAMES)
    assert len(MAIN) == 28 and set(MAIN).issubset(panel)
    save(archive, "matched_all_42_metrics.csv")
    save(score(panel, MAIN), "matched_main_28_metrics.csv")
    us = panel.loc[panel.market.eq("US")]
    original = read(EVALUATION / "benchmark_panel.csv.gz").query("market == 'US'")
    paired = us.loc[us.date.ge("2021")].merge(original[META[:4]], on=KEYS, suffixes=("", "_original"),
                                               how="outer", validate="one_to_one")
    assert len(paired) == 2 * 1483
    np.testing.assert_allclose(paired.loss, paired.loss_original, atol=1e-12, rtol=0)
    slices = pd.concat([score(us.loc[us.date.lt("2021")]).assign(period="2020"),
                        score(us.loc[us.date.ge("2021")]).assign(period="2021-2026")])
    save(slices, "matched_us_subperiod_metrics.csv")
    main = score(us.loc[us.date.ge("2021")], MAIN).merge(score(original, MAIN), on=["market", "alpha", "model_id"],
                                                        suffixes=("_matched", "_legacy"), validate="one_to_one")
    main["matched_minus_legacy_pinball"] = main.quantile_loss_matched - main.quantile_loss_legacy
    save(main, "us_same_dates_matched_vs_legacy_main_28.csv")


def fresh_enhanced():
    raw = read(EVALUATION / "original_refit/US_components.csv.gz")
    index = np.flatnonzero(raw.eligible.to_numpy())
    eligible = raw.iloc[index].reset_index(drop=True)
    paths, grids = [], []
    for alpha in ALPHAS:
        print("Fitting original-split US enhanced benchmarks", alpha, flush=True)
        forecasts, grid = build_candidates(raw, eligible, index, alpha)
        paths.append(pd.DataFrame(dict(market="US", alpha=alpha, date=eligible.Date,
                                       loss=eligible.Loss, split=eligible.Split, lag_vix=eligible.VIX_Lag1,
                                       rank=eligible.VIX_Percentile_Lag1, **forecasts)))
        grids.extend(dict(market="US", alpha=alpha, **row) for row in grid)
    save(pd.concat(paths), "fresh_us_enhanced_forecasts.csv.gz")
    save(pd.DataFrame(grids), "fresh_us_enhanced_validation_grid.csv")


def fresh_us():
    legacy_path = EVALUATION / "us_baseline_refit/baseline_panel.csv.gz"
    state = read(EVALUATION / "original_refit/US_components.csv.gz")
    daily = read(EVALUATION / "original_refit/daily_forecasts.csv.gz").query("market == 'US'").copy()
    daily = daily.replace({"model_id": {**ALIGNED_NAMES, "qr": "R4", "gjr": "GJR", "garch": "R1"}})
    fresh = add_aligned_legacy(wide_forecasts(daily, state), legacy_path)
    verify_scores(score(fresh), read(legacy_path.parent / "baseline_metrics.csv"))
    enhanced = read(OUT / "fresh_us_enhanced_forecasts.csv.gz").query("split == 'Test'")
    assert len(enhanced) == len(fresh)
    paired_losses = fresh[[*KEYS, "loss"]].merge(
        enhanced[[*KEYS, "loss"]], on=KEYS, how="outer", validate="one_to_one")
    np.testing.assert_allclose(paired_losses.loss_x, paired_losses.loss_y, atol=1e-12, rtol=0)
    fresh = fresh.merge(enhanced.drop(columns=["split", "loss", "lag_vix", "rank"]), on=KEYS,
                        validate="one_to_one")
    save(fresh, "fresh_us_all_42_test_forecasts.csv.gz")
    metrics = score(fresh)
    assert metrics.groupby("alpha").size().eq(42).all()
    save(metrics, "fresh_us_all_42_metrics.csv")
    save(score(fresh, MAIN), "fresh_us_main_28_metrics.csv")
    aligned = read(EVALUATION / "aligned/benchmark_panel.csv.gz").rename(columns=ALIGNED_NAMES)
    same_dates = aligned.loc[aligned.market.eq("US") & aligned.date.ge("2021")]
    aligned_losses = same_dates[[*KEYS, "loss"]].merge(
        fresh[[*KEYS, "loss"]], on=KEYS, how="outer", suffixes=("_matched", "_fresh"),
        validate="one_to_one")
    np.testing.assert_allclose(aligned_losses.loss_matched, aligned_losses.loss_fresh, atol=1e-12, rtol=0)
    same_scores = score(same_dates).merge(metrics, on=["market", "alpha", "model_id"],
                                         suffixes=("_matched", "_fresh"), validate="one_to_one")
    assert len(same_scores) == len(metrics)
    same_scores["matched_minus_fresh_pinball"] = same_scores.quantile_loss_matched - same_scores.quantile_loss_fresh
    save(same_scores, "us_same_dates_matched_vs_fresh_all_42.csv")
    legacy_metrics = read(EVALUATION / "benchmark_metrics.csv").query("market == 'US'").copy()
    legacy_scores = read(EVALUATION / "blend_scores.csv").query(
        "snapshot == 'expanded' and market == 'US' and split == 'Test' and model in ['implied_tail', 'adaptive']")
    legacy_metrics = pd.concat([legacy_metrics, legacy_scores.assign(
        model_id=legacy_scores.model.replace({"implied_tail": "tail"}))], ignore_index=True)
    paired = metrics.merge(legacy_metrics[["market", "alpha", "model_id", "quantile_loss", "violations",
                                           "violation_rate_pct"]], on=["market", "alpha", "model_id"],
                           validate="one_to_one", suffixes=("_fresh", "_archived"))
    assert len(paired) == len(metrics)
    paired["fresh_minus_archived_pinball"] = paired.quantile_loss_fresh - paired.quantile_loss_archived
    save(paired, "fresh_us_vs_legacy_all_42.csv")
    old = read(legacy_path.parent / "baseline_archive_verification.csv")
    assert old["different_at_1e-10"].eq(0).sum() == 6
    compared = old.merge(paired, on=["market", "alpha", "model_id"], validate="one_to_one")
    np.testing.assert_allclose(compared.fresh_pinball, compared.quantile_loss_fresh, atol=1e-12, rtol=0)
    np.testing.assert_allclose(compared.archived_pinball, compared.quantile_loss_archived, atol=1e-12, rtol=0)
    save(old.assign(fresh_minus_archived_pinball=old.fresh_pinball-old.archived_pinball),
         "fresh_us_legacy_comparator_path_differences.csv")


def nasdaq():
    folder = EVALUATION / "nasdaq_holdout"
    raw = read(folder / "Nasdaq100_components.csv.gz")
    panel = wide_forecasts(read(folder / "daily_forecasts.csv.gz"), raw)
    verify_scores(score(panel), read(folder / "main_metrics.csv"))
    grid = read(EVALUATION / "aligned/benchmark_validation_grid.csv").query("market == 'US' and selected")
    e = raw.loc[raw.eligible].copy()
    y, vix, sigma, location, nu = (raw[col].to_numpy() for col in
                                  ["Loss", "VIX_Lag1", "gjr_sigma", "gjr_mu", "gjr_nu"])
    location = -location
    available = np.isfinite(vix) & (vix > 0) & np.isfinite(sigma) & np.isfinite(y)
    take = available.cumsum()[raw.eligible.to_numpy()] - 1
    iv = implied_scale(y[available] - location[available], sigma[available], vix[available])
    lag_loss = raw.Loss.shift().abs().to_numpy()
    x = np.column_stack([np.ones(len(y)), lag_loss, vix / np.sqrt(252)])
    sessions = np.flatnonzero(np.isfinite(x).all(axis=1) & np.isfinite(y))
    daily, settings = [], []
    for alpha in ALPHAS:
        g = e[f"gjr_base_var_{alpha}"].to_numpy()
        giv = student_threshold(location[available], iv, nu[available], alpha)[take]
        current = {"market": "Nasdaq100", "alpha": alpha, "date": e.Date,
                   "split": e.Split, "loss": e.Loss}
        for model, adapter, base, scale in (
            ("GJR_ECI", "B5", g, e.gjr_sigma.to_numpy()),
            ("GJR_IV_ECI", "B5", giv, iv[take]),
            ("GJR_IV_LQT", "B7", giv, iv[take]),
            ("GJR_IV_LQT_VIX", None, giv, iv[take]),
        ):
            params = json.loads(grid.loc[grid.alpha.eq(alpha) & grid.model_id.eq(model), "parameters"].item())
            residual = (e.Loss.to_numpy() - base) / scale
            if adapter:
                correction = thresholds(adapter, residual, alpha, **params)
            else:
                correction = tracking_with_vix(residual, vix[raw.eligible], alpha, **params)
            current[model] = base + scale * correction
            settings.append(dict(alpha=alpha, model_id=model, parameters=json.dumps(params),
                                 source="matched S&P 500 2018–2019 validation"))
        path = np.full(len(y), np.nan)
        path[sessions] = caviar_path(y[sessions], x[sessions], sessions, alpha)
        current["IV_CAViaR"] = path[raw.eligible]
        settings.append(dict(alpha=alpha, model_id="IV_CAViaR",
                             parameters=json.dumps(FIXED["IV_CAViaR"]), source="fixed causal specification"))
        daily.append(pd.DataFrame(current))
    extra = pd.concat(daily, ignore_index=True)
    save(extra, "nasdaq_shared_input_forecasts.csv.gz")
    save(pd.DataFrame(settings), "nasdaq_shared_input_settings.csv")
    extra = extra.query("split == 'Test'").drop(columns=["split", "loss"])
    assert len(extra) == len(panel)
    panel = panel.merge(extra, on=KEYS, how="left", validate="one_to_one")
    metrics = score(panel).rename(columns={"dq_vix_p": "dq_vxn_p"})
    save(metrics, "nasdaq_all_metrics.csv")
    save(metrics[metrics.model_id.isin(["ViQBlend-equal", "ViQBlend-validation-pooled", "gjr", *extra.columns[3:]])],
         "nasdaq_metrics_with_shared_input.csv")


def paired_tests():
    for filename, is_matched in [("benchmark_panel.csv.gz", False), ("aligned/benchmark_panel.csv.gz", True)]:
        panel = read(EVALUATION / filename).rename(columns=ALIGNED_NAMES)
        archive = read((EVALUATION / filename).with_name("benchmark_pairs.csv"))
        if is_matched:
            archive = archive.replace({"candidate": ALIGNED_NAMES, "comparator": ALIGNED_NAMES})
        candidates = ["ViQBlend", "equal_weight", "validation_pooled"]
        rows = []
        for (market, alpha), group in panel.sort_values("date").groupby(["market", "alpha"]):
            losses = {col: pinball(group.loss, group[col], alpha) for col in panel if col not in META}
            log_vix = np.log(group.lag_vix.to_numpy())
            instruments = np.column_stack([np.ones(len(group)), (group["rank"] > .8).to_numpy(),
                                           (log_vix - log_vix.mean()) / log_vix.std()])
            for candidate, comparator in product(candidates, losses):
                if candidate == comparator:
                    continue
                delta = losses[candidate] - losses[comparator]
                expected = predictive_ability(delta, group["rank"].to_numpy(), group.lag_vix.to_numpy())
                moments = delta[:, None] * instruments
                average = moments.mean(axis=0)
                centered = moments - average
                n = len(delta)
                bandwidth = expected["hac_bandwidth"]
                covariance = centered.T @ centered / n
                for lag in range(1, bandwidth + 1):
                    term = centered[lag:].T @ centered[:-lag] / n
                    covariance += (1 - lag / (bandwidth + 1)) * (term + term.T)
                dm = average[0] * np.sqrt(n / covariance[0, 0]) if covariance[0, 0] > 0 else np.nan
                gw = (n * average @ np.linalg.solve(covariance, average)
                      if np.linalg.matrix_rank(covariance) == len(average) else np.nan)
                np.testing.assert_allclose([2 * norm.sf(abs(dm)), chi2.sf(gw, 3)],
                                           [expected["dm_p"], expected["conditional_moment_p"]], atol=1e-12)
                rows.append(dict(market=market, alpha=alpha, candidate=candidate, comparator=comparator,
                                 N=n, difference=delta.mean(), dm_z=dm, gw_chi2=gw, gw_df=3, **expected))
        output = pd.DataFrame(rows)
        keys = ["market", "alpha", "candidate", "comparator"]
        matched = archive.query("block_length == 20").merge(output, on=keys, suffixes=("_saved", "_new"))
        assert len(matched) > 0
        for col in ["dm_p", "conditional_moment_p", "difference"]:
            np.testing.assert_allclose(matched[f"{col}_saved"], matched[f"{col}_new"], atol=1e-11, rtol=0)
        save(output, "matched_dm_gw.csv" if is_matched else "original_dm_gw.csv")


def archived_extracts():
    original = read(EVALUATION / "blend_weights.csv").query("snapshot == 'expanded' and model in ['validation_market','validation_pooled']")
    rows = []
    for row in original.itertuples(index=False):
        rows.append(dict(split="original frozen", fit="pooled" if row.model == "validation_pooled" else row.market,
                         alpha=row.alpha, QR=row.QR, GJR=row.GJR, tail=row.implied_tail, E=row.adaptive))
    for label, name in [("matched", "aligned"), ("original fresh", "original_refit")]:
        saved = json.loads((EVALUATION / name / "weights.json").read_text())
        for alpha, panels in saved.items():
            for fit, weights in {"pooled": panels["pooled"], **panels["market"]}.items():
                rows.append(dict(split=label, fit=fit, alpha=float(alpha),
                                 **dict(zip(["QR", "GJR", "tail", "E"], weights, strict=True))))
    save(pd.DataFrame(rows).drop_duplicates(), "exact_blend_weights.csv")

    blend = read(EVALUATION / "blend_scores.csv").query("split == 'Test'")
    standalone = blend[blend.model.isin(["QR", "GJR", "implied_tail", "adaptive"])]
    removals = blend[blend.model.str.startswith("exclude_")]
    for frame, name in [(standalone, "standalone_components"), (removals, "leave_one_out")]:
        assert len(frame.query("snapshot == 'expanded'")) == 16
        save(frame, f"{name}.csv")
    sensitivity = read(EVALUATION / "blend_sensitivity.csv")
    save(sensitivity.query("split == 'Test'"), "sensitivity_test_scores.csv")

    omitted = sorted(set(BENCHMARK_NAMES) - {
        "R1", "R2", "R4", "TWC", "RWC", "GJR", "GJR_R2", *(f"B{i}" for i in range(1, 9))})
    assert len(omitted) == 11
    tuning = []
    for split, source in [("original", EVALUATION), ("matched", EVALUATION / "aligned")]:
        grid = read(source / "benchmark_validation_grid.csv")
        tuned = grid[grid.model_id.isin(omitted)].assign(split=split, configuration_type="validation grid")
        fixed = [
            dict(split=split, configuration_type="fixed specification", market=market, alpha=alpha,
                 model_id=model, parameters=json.dumps(FIXED[model], sort_keys=True), selected=True)
            for market, alpha, model in product(["India", "US"], ALPHAS, sorted(set(omitted) - set(tuned.model_id)))
        ]
        tuning.extend([tuned, pd.DataFrame(fixed)])
        regimes = read(source / "benchmark_regimes.csv")
        save(regimes.query("model_id in ['GJR_ECI', 'GJR_IV_ECI']"), f"{split}_shared_input_vix_regimes.csv")
    tuning = pd.concat(tuning, ignore_index=True)
    save(tuning, "tuning_grids_additional_models.csv")
    selected = tuning.loc[tuning.selected]
    assert selected.groupby(["split", "market", "alpha"]).size().eq(11).all()
    save(selected, "tuning_selected_additional_models.csv")


def isolated_scale():
    panels = load_snapshot("expanded", RESULTS / "backfilled")
    rows = []
    for panel in panels.values():
        for window in (252, 504, len(panel.loss)):
            paths = []
            for alpha in ALPHAS:
                base, sigma, loss, ranks = expert_inputs(panel.eligible, alpha)
                experts, prior, _, _, centre = variant_bank(panel.eligible, alpha, panel.constants)
                scales = trailing_mean(sigma, window, sigma[0])
                experts, _ = changed_experts(experts, base, sigma, loss, ranks, alpha, centre, scales)
                mixed = adaptive_mix(experts, loss, alpha, scales, panel.settings["adaptive_rate"],
                                     panel.settings["adaptive_share"], prior)
                parts = panel.components[alpha].copy()
                parts[:, -1] = mixed
                paths.append(panel.blend(alpha, parts))
            model = "scale_only_expanding" if window == len(panel.loss) else f"scale_only_rolling_{window}"
            metrics, _ = score_pair(panel, model, paths)
            rows.extend(metrics)
    save(pd.DataFrame(rows), "sensitivity_scale_only.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit-enhanced", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.refit_enhanced or not (OUT / "fresh_us_enhanced_forecasts.csv.gz").exists():
        fresh_enhanced()
    for run in (matched, fresh_us, nasdaq, paired_tests, archived_extracts, isolated_scale):
        print(run.__name__, flush=True)
        run()
