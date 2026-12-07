"""Causal benchmark forecasts and VaR evaluation (scores, coverage tests, Reality Check)."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.signal import lfilter
from scipy.sparse import csc_matrix
from scipy.stats import binomtest, chi2, genpareto, norm, t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baseline_adapters import thresholds
from causal_forecasts import fit_quantile_coefficients
from experiment_metrics import block_bootstrap, coverage_metrics, pinball
from run_viqblend import ALPHAS, RESULTS, load_market
from viqblend import empirical_forecast, implied_scale

BLOCKS = (10, 20, 40)
SEED = 20261201
KEYS = ["market", "alpha", "date"]
TEST_ONLY = ["market", "alpha", "date", "loss"]
IV_FEEDBACK_RATES = (.025, .05)
ORIGINAL_MODELS = (*(f"B{i}" for i in range(1, 9)), "R1", "R2", "R3", "R4",
                   "TWC", "RWC", "GJR", "GJR_R2", "ViQBlend")
IV_EXTRACT_SHA256 = "39a17d82b6cafc19977c150db5917ac27db952527788d0d3f39e83e8686d1e20"
ALIGNED_ALIASES = {"qr": "R4", "gjr": "GJR", "garch": "R1"}
ARCHIVE_GJR = "robustness/GJR_base/GJR_GARCH_t_base"
ARCHIVE_FAMILIES = {
    "results/vtag_e_20261201/daily_forecasts.csv": "main",
    "results/daily_forecasts.csv": "original",
    "results/robustness_forecasts.csv": "robustness",
    "results/retuned_20261201_final/daily_forecasts.csv": "retuned",
    "results/audit_round2/safety_rerun/daily_forecasts.csv": "safety_rerun",
}


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def loss_unit_feedback(base, loss, alpha, rate, s0):
    """Replay the same realized-breach feedback used by the historical IV-t trial."""
    out = np.empty(len(base))
    state = 0.
    for i, (prior, observed) in enumerate(zip(base, loss, strict=True)):
        out[i] = prior + state
        state += rate * s0 * (float(observed > out[i]) - alpha)
    return out


def student_threshold(location, scale, nu, alpha):
    return location + scale * student_t.ppf(1 - alpha, nu) * np.sqrt((nu - 2) / nu)


def caviar_path(loss, x, sessions, alpha, min_history=504, init=126, refit=21, window=1260):
    """Fit a stable CAViaR recursion by profiling its lag coefficient on completed rows.

    For fixed rho, q[t] = rho*q[t-1] + x[t] @ beta is linear in beta after
    filtering each feature. Re-estimation re-filters the eligible input sequence.
    """
    forecast = np.full(len(loss), np.nan)
    persistence = (.25, .5, .75, .9, .97)
    filtered = [lfilter([1.], [1., -rho], x, axis=0) for rho in persistence]
    seed_decay = [rho ** np.arange(1, len(x) + 1) for rho in persistence]
    if len(loss) <= min_history:
        return forecast
    seed = np.quantile(loss[:init], 1 - alpha)
    last_fit = -refit
    for i in range(min_history, len(loss)):
        if sessions[i] - last_fit >= refit:
            history = slice(max(init, i - window), i)
            candidates = []
            for j, features in enumerate(filtered):
                adjusted = loss[history] - seed * seed_decay[j][history]
                design = features[history]
                # Solve the pinball LP's dual, with one equality per coefficient.
                fit = linprog(-adjusted, A_eq=csc_matrix(design.T), b_eq=np.zeros(design.shape[1]),
                              bounds=(-alpha, 1-alpha), method="highs")
                if not fit.success:
                    raise RuntimeError(f"CAViaR regression failed: {fit.message}")
                coefficients = -fit.eqlin.marginals
                score = pinball(adjusted, design @ coefficients, alpha).mean()
                candidates.append((score, j, coefficients))
            _, chosen, beta = min(candidates, key=lambda candidate: candidate[0])
            last_fit = sessions[i]
        forecast[i] = filtered[chosen][i] @ beta + seed * seed_decay[chosen][i]
    return forecast


def direct_levels(raw, alpha, min_history=504, refit=21):
    """Match the direct log-VIX regression's timing, replacing log VIX by levels."""
    features = np.column_stack([np.ones(len(raw)), raw.VIX_Lag1, raw.RV_21])
    loss = raw.Loss.to_numpy()
    predictors = np.isfinite(features).all(axis=1)
    completed = predictors & np.isfinite(loss)
    forecast = np.full(len(loss), np.nan)
    last_fit = -refit
    for i in np.flatnonzero(predictors):
        available = completed[:i]
        if available.sum() < min_history:
            continue
        if i - last_fit >= refit:
            beta, _ = fit_quantile_coefficients(features[:i][available], loss[:i][available], 1 - alpha)
            last_fit = i
        forecast[i] = features[i] @ beta
    return forecast


def pot_forecast(loss, location, scale, fallback, alpha, window, threshold_quantile,
                 min_history=252, refit=21):
    """Fit a GPD to completed rolling upper-tail innovations; retain an empirical fallback."""
    innovations = (loss - location) / scale
    forecast = empirical_forecast(loss, location, scale, fallback, alpha, window)
    tail = np.nan
    for i in range(min_history, len(loss)):
        if (i - min_history) % refit == 0:
            sample = innovations[max(0, i-window):i]
            threshold = np.quantile(sample, threshold_quantile)
            excess = sample[sample > threshold] - threshold
            tail = np.nan
            if len(excess) >= 25:
                shape, _, width = genpareto.fit(excess, floc=0)
                probability = 1 - alpha * len(sample) / len(excess)
                if 0 < probability < 1 and width > 0:
                    tail = threshold + genpareto.ppf(probability, shape, scale=width)
        if np.isfinite(tail):
            forecast[i] = location[i] + scale[i] * tail
    return forecast


def cop_correction(scores, alpha, *, lr, window, scale):
    """One-step signed-score COP update, exposing the upstream ECDF coefficient."""
    predicted = np.zeros(len(scores))
    base = 0.
    for t, realized in enumerate(scores[:-1]):
        hist = scores[max(0, t-window):t]
        step = lr * np.ptp(hist) if t else lr
        base += step * (float(realized > predicted[t]) - alpha)
        ecdf_error = np.mean(hist <= base) - (1 - alpha) if t >= window else 0.
        predicted[t+1] = base - step * scale * ecdf_error
    return predicted


def tracking_with_vix(scores, vix, alpha, *, lr, p_order):
    """The linear B7 update with a past-only standardized log-VIX covariate."""
    coefficients = np.r_[np.full(p_order + 1, 1 / p_order), 0.]
    design = np.ones((len(scores), p_order + 2))
    lagged = pd.Series(np.log(vix))
    past = lagged.shift(1).rolling(252, min_periods=21)
    normalized = ((lagged - past.mean()) / past.std()).to_numpy()
    design[:, -1] = np.where(np.isfinite(normalized), normalized, 0.)
    for j in range(p_order):
        design[p_order:, j] = scores[j:len(scores)-p_order+j]
    out = np.zeros(len(scores))
    for i in range(p_order, len(scores)):
        x = design[i]
        out[i] = coefficients @ x
        coefficients += lr * (float(scores[i] > out[i]) - alpha) * x
    return out


def build_candidates(raw, eligible, indices, alpha):
    """Return selected forecasts on eligible dates and the complete validation grid.

    Raw requires point-in-time symmetric and GJR locations, scales, Student-t
    degrees of freedom and thresholds. Eligible is the original-order subset
    with VIX through the forecast origin and valid base forecasts.
    """
    index = np.asarray(indices)
    np.testing.assert_array_equal(raw.iloc[index].Date, eligible.Date)
    y = raw.Loss.to_numpy(float)
    this_y = y[index]
    vix = raw.VIX_Lag1.to_numpy(float)
    is_val = eligible.Split.eq("Validation").to_numpy()
    is_train = eligible.Split.eq("Train").to_numpy()
    if not is_val.any() or not is_train.any():
        raise ValueError("Need eligible training and validation observations")
    candidates, grid = {}, []
    s0 = raw.garch_sigma.to_numpy()[index][is_train].mean()

    def choose(name, settings, model):
        trials = []
        for parameters in settings:
            forecast = model(**parameters)
            validation = forecast[is_val]
            if not np.isfinite(validation).all():
                raise ValueError(f"{name} returned a nonfinite validation forecast: {parameters}")
            score = float(pinball(this_y[is_val], validation, alpha).mean())
            violations = int((this_y[is_val] > validation).sum())
            trials.append((score, parameters, forecast, violations))
        best = int(np.argmin([trial[0] for trial in trials]))
        candidates[name] = trials[best][2]
        for i, (score, params, _, violations) in enumerate(trials):
            grid.append({"model_id": name, "parameters": json.dumps(params, sort_keys=True),
                         "validation_pinball": score, "validation_breaches": violations,
                         "validation_N": int(is_val.sum()), "selected": i == best})

    bases = {}
    for tag in ("garch", "gjr"):
        sigma = raw[f"{tag}_sigma"].to_numpy()
        location = -raw[f"{tag}_mu"].to_numpy()
        dof = raw[f"{tag}_nu"].to_numpy()
        available = np.isfinite(vix) & (vix > 0) & np.isfinite(sigma) & np.isfinite(y)
        if not available[index].all():
            raise ValueError("Missing base forecasts or lagged VIX on eligible dates")
        implied = implied_scale(y[available] - location[available], sigma[available], vix[available])
        taken = available.cumsum()[index] - 1
        base = raw[f"{tag}_base_var_{alpha}"].to_numpy()[index]
        implied_t = student_threshold(location[available], implied, dof[available], alpha)[taken]
        bases[tag] = (base, sigma[index])
        bases[f"{tag}_iv"] = (implied_t, implied[taken])

    iv_t, _ = bases["garch_iv"]
    choose("IV_t_feedback", [{"rate": rate} for rate in IV_FEEDBACK_RATES],
           lambda rate: loss_unit_feedback(iv_t, this_y, alpha, rate, s0))
    candidates["GJR_IV_t"] = bases["gjr_iv"][0]
    candidates["R4_levels"] = direct_levels(raw, alpha)[index]

    lagged_loss = raw.Loss.shift().to_numpy()
    sav = np.column_stack([np.ones(len(raw)), np.abs(lagged_loss)])
    for label, x in (("CAViaR", sav), ("IV_CAViaR", np.column_stack([sav, vix / np.sqrt(252)]))):
        available = np.flatnonzero(np.isfinite(x).all(axis=1) & np.isfinite(y))
        path = np.full(len(raw), np.nan)
        path[available] = caviar_path(y[available], x[available], available, alpha)
        candidates[label] = path[index]

    scale = raw.gjr_sigma.to_numpy()
    location = -raw.gjr_mu.to_numpy()
    fallback = raw[f"gjr_base_var_{alpha}"].to_numpy()
    available = np.isfinite(scale) & np.isfinite(y)
    positions = available.cumsum()[index] - 1
    choose("GJR_FHS", [{"window": window} for window in (504, 1260)],
           lambda window: empirical_forecast(y[available], location[available], scale[available],
                                             fallback[available], alpha, window)[positions])
    choose("GJR_EVT", [{"window": window, "threshold_quantile": quantile}
                       for window, quantile in product((504, 1260), (.85, .90))],
           lambda window, threshold_quantile: pot_forecast(y[available], location[available],
                                                            scale[available], fallback[available], alpha,
                                                            window, threshold_quantile)[positions])

    methods = {
        "ECI": ("B5", [{"lr": lr, "window": w} for lr, w in product((.01, .05, .1, .5), (100, 252))]),
        "LQT": ("B7", [{"lr": lr, "p_order": p} for lr, p in product((.001, .01, .05, .1), (1, 2))]),
        "COP": (None, [{"lr": lr, "window": w, "scale": c}
                       for lr, w, c in product((.01, .05, .1, .5), (100, 252), (0., .25, .5, 1., 2.))]),
        "TWC": ("TWC", [{"window": w} for w in (126, 252, 504)]),
        "RWC": ("RWC", [{"window": 252, "decay": decay} for decay in (.97, .99, .995)]),
    }
    for family in ("garch", "gjr", "gjr_iv"):
        base, sigma = bases[family]
        scores = (this_y - base) / sigma
        for method, (adapter, settings) in methods.items():
            if family == "garch" and method != "COP":
                continue
            if method == "COP":
                choose(f"{family.upper()}_COP_tuned", settings,
                       lambda **params: base + sigma * cop_correction(scores, alpha, **params))
            else:
                choose(f"{family.upper()}_{method}", settings,
                       lambda **params: base + sigma * thresholds(adapter, scores, alpha, **params))
        if family != "garch":
            choose(f"{family.upper()}_LQT_VIX", methods["LQT"][1],
                   lambda **params: base + sigma * tracking_with_vix(scores, vix[index], alpha, **params))
    for name, forecast in candidates.items():
        evaluated = eligible.Split.ne("Train").to_numpy()
        if not np.isfinite(forecast[evaluated]).all():
            raise ValueError(f"Incomplete validation or test forecasts for {name}")
    return candidates, grid


def augmented_dq(loss, threshold, alpha, lag_vix, ranks):
    """DQ adds log VIX and the high-rank indicator to the six standard instruments."""
    h = (loss > threshold).astype(float) - alpha
    n = len(loss)
    features = np.column_stack([np.ones(n-4), threshold[4:], np.log(lag_vix[4:]),
                                (ranks[4:] > .8).astype(float)] +
                               [h[4-lag:n-lag] for lag in range(1, 5)])
    if np.linalg.matrix_rank(features) < features.shape[1]:
        return np.nan
    fit = features @ np.linalg.lstsq(features, h[4:], rcond=None)[0]
    return float(chi2.sf(fit @ fit / (alpha * (1-alpha)), features.shape[1]))


def circular_block_means(values, block_size, draws, seed=SEED):
    """Common circular moving blocks, with the terminal block truncated to sample length."""
    values = np.asarray(values)
    n = len(values)
    block_size = min(n, block_size)
    rows = np.arange(n)
    doubled = np.concatenate([values, values[:block_size-1]], axis=0)
    cumulative = np.concatenate([np.zeros_like(values[:1]), np.cumsum(doubled, axis=0)])
    full = cumulative[rows + block_size] - cumulative[rows]
    n_blocks, remainder = divmod(n, block_size)
    starts = np.random.default_rng(seed).integers(n, size=(draws, n_blocks + bool(remainder)))
    sums = full[starts[:, :n_blocks]].sum(axis=1)
    if remainder:
        partial = cumulative[rows + remainder] - cumulative[rows]
        sums += partial[starts[:, -1]]
    return sums / n


def reality_check(improvements, block_size, draws):
    """White max statistic under the least-favorable null, centered by candidate."""
    gains = improvements.mean(axis=0)
    bootstrap_gains = circular_block_means(improvements, block_size, draws) - gains
    maxima = bootstrap_gains.max(axis=1)
    adjusted = (1 + (maxima[:, None] >= gains).sum(axis=0)) / (draws + 1)
    best = int(np.argmax(gains))
    return {"family_p": float(adjusted[best]), "candidate_adjusted_p": adjusted,
            "best": best, "best_gain": float(gains[best])}


def regime_intervals(hits, member, blocks=BLOCKS, draws=2000):
    """Resample the full session sequence and divide resampled hits by membership."""
    if not np.any(member):
        return []
    values = np.column_stack([hits & member, member]).astype(float)
    observed = int((hits & member).sum())
    total = int(member.sum())
    interval = binomtest(observed, total).proportion_ci()
    rows = []
    for size in blocks:
        averages = circular_block_means(values, size, draws)
        valid = averages[:, 1] > 0
        rates = averages[valid, 0] / averages[valid, 1]
        lo, hi = np.quantile(rates, [.025, .975]) if rates.size else (np.nan, np.nan)
        rows.append({"N": total, "violations": observed, "rate_pct": 100 * observed / total,
                     "exact_low_pct": 100 * interval.low, "exact_high_pct": 100 * interval.high,
                     "block_length": size, "moving_low_pct": 100 * lo, "moving_high_pct": 100 * hi,
                     "bootstrap_draws_with_regime": int(valid.sum())})
    return rows


def predictive_ability(delta, ranks, lag_vix):
    """Newey-West DM and conditional moment diagnostics for paired pinball loss."""
    n = len(delta)
    log_vix = np.log(lag_vix)
    instruments = np.column_stack([np.ones(n), (ranks > .8),
                                   (log_vix - log_vix.mean()) / log_vix.std()])
    moments = delta[:, None] * instruments
    average = moments.mean(axis=0)
    centered = moments - average
    bandwidth = int(np.floor(4 * (n / 100) ** (2 / 9)))
    covariance = centered.T @ centered / n
    for lag in range(1, bandwidth+1):
        term = centered[lag:].T @ centered[:-lag] / n
        covariance += (1 - lag / (bandwidth + 1)) * (term + term.T)
    dm = 2 * norm.sf(abs(average[0]) * np.sqrt(n / covariance[0, 0])) if covariance[0, 0] > 0 else np.nan
    cpa = np.nan
    if np.linalg.matrix_rank(covariance) == len(average):
        cpa = chi2.sf(n * average @ np.linalg.solve(covariance, average), len(average))
    return {"dm_p": dm, "conditional_moment_p": cpa, "hac_bandwidth": bandwidth}


def build_historical():
    """Augment the repository's frozen test panel with newly constructed comparators."""
    reference = RESULTS / "backfilled"
    regressions = read(reference / "inputs/R4.csv")
    old = read(ROOT / "results/baselines/backfilled/daily_paths.csv.gz")
    frames, grids, daily = [], [], []
    for market in ("India", "US"):
        raw, eligible, indices = load_market(market, regressions, ROOT / "data/expanded/processed",
                                             reference / "inputs")
        for alpha in ALPHAS:
            forecasts, trials = build_candidates(raw, eligible, indices, alpha)
            frame = pd.DataFrame({"market": market, "alpha": alpha, "date": eligible.Date,
                                  "loss": eligible.Loss, "split": eligible.Split,
                                  "lag_vix": eligible.VIX_Lag1, "rank": eligible.VIX_Percentile_Lag1,
                                  **forecasts})
            test = frame.loc[frame.split.eq("Test")].drop(columns="split")
            matched_old = old.loc[old.market.eq(market) & old.alpha.eq(alpha)].sort_values("date")
            np.testing.assert_array_equal(test.date, matched_old.date)
            np.testing.assert_allclose(test.loss, matched_old.loss, atol=1e-12, rtol=0)
            frames.append(matched_old.merge(test.drop(columns="loss"), on=KEYS, validate="one_to_one"))
            daily.append(frame)
            grids.extend({"market": market, "alpha": alpha, **trial} for trial in trials)
            print(f"{market} {alpha}: {len(forecasts)} new comparators", flush=True)
    panel = pd.concat(frames, ignore_index=True)
    verify_archived_iv(panel)
    return panel, pd.DataFrame(grids), pd.concat(daily, ignore_index=True)


def build_aligned(aligned):
    """Fit enhanced benchmarks on the shared 2010–2017/2018–2019/2020+ split."""
    prediction = read(aligned / "daily_forecasts.csv.gz")
    prediction["model_id"] = prediction["model_id"].replace(ALIGNED_ALIASES)
    gold = prediction[TEST_ONLY].drop_duplicates()
    wide = prediction.pivot(index=KEYS, columns="model_id", values="predicted_var").reset_index()
    wide.columns.name = None
    daily, grids = [], []
    for market in ("India", "US"):
        raw = read(aligned / f"{market}_components.csv.gz")
        index = np.flatnonzero(raw.eligible.to_numpy())
        eligible = raw.iloc[index].reset_index(drop=True)
        for alpha in ALPHAS:
            forecasts, trials = build_candidates(raw, eligible, index, alpha)
            forecast = pd.DataFrame({"market": market, "alpha": alpha, "date": eligible.Date,
                                     "loss": eligible.Loss, "split": eligible.Split,
                                     "lag_vix": eligible.VIX_Lag1, "rank": eligible.VIX_Percentile_Lag1,
                                     **forecasts, "GJR": eligible[f"gjr_base_var_{alpha}"],
                                     "R4": eligible[f"qr_{alpha}"]})
            daily.append(forecast)
            grids.extend({"market": market, "alpha": alpha, **trial} for trial in trials)
            print(f"{market} {alpha} aligned: {len(forecasts)} new comparators", flush=True)
    forecasts = pd.concat(daily, ignore_index=True)
    test = forecasts.loc[forecasts.split.eq("Test")].drop(columns="split")
    paired = test[TEST_ONLY].merge(gold, how="outer", on=KEYS, validate="one_to_one")
    np.testing.assert_allclose(paired.loss_x, paired.loss_y, atol=1e-12, rtol=0)
    test = test.drop(columns=[name for name in ("GJR", "R4") if name in wide])
    return test.merge(wide, on=KEYS, validate="one_to_one"), pd.DataFrame(grids), forecasts


def add_aligned_legacy(panel, path):
    legacy = read(path)
    paired = panel[TEST_ONLY].merge(legacy[TEST_ONLY], how="outer", on=KEYS, validate="one_to_one")
    np.testing.assert_allclose(paired.loss_x, paired.loss_y, atol=1e-12, rtol=0)
    overlapping = [x for x in legacy if x not in TEST_ONLY and x in panel]
    return panel.drop(columns=overlapping).merge(legacy.drop(columns="loss"), on=KEYS,
                                                  validate="one_to_one")


def verify_archived_iv(panel):
    """Verify the complete US 99% IV forecast path against the earlier saved result."""
    source = RESULTS / "archived_us99/daily_forecasts.csv"
    details = json.loads((source.parent / "provenance.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != IV_EXTRACT_SHA256:
        raise ValueError("Unexpected historical IV Student-t archive checksum")
    archived = read(source).sort_values("date")
    us = panel.loc[panel.market.eq("US") & panel.alpha.eq(.01)].sort_values("date")
    np.testing.assert_array_equal(us.date, archived.date)
    np.testing.assert_allclose(us.loss, archived.loss, atol=1e-12, rtol=0)
    np.testing.assert_allclose(us.IV_t_feedback, archived.predicted_var, atol=1e-12, rtol=0)
    expected = details["test"]
    np.testing.assert_allclose(pinball(us.loss, us.IV_t_feedback, .01).mean(),
                               expected["mean_pinball_loss"], atol=1e-12, rtol=0)
    if int((us.loss > us.IV_t_feedback).sum()) != expected["breaches"]:
        raise ValueError("Historical IV Student-t breach count changed")


def add_blends(panel, path):
    daily = read(path)
    names = ("equal_weight", "validation_pooled", "validation_market")
    daily = daily.loc[daily.snapshot.eq("expanded") & daily.split.eq("Test") & daily.model.isin(names)]
    forecast = daily.pivot(index=KEYS, columns="model", values="predicted_var").reset_index()
    forecast.columns.name = None
    added = panel.merge(forecast, on=KEYS, how="left", validate="one_to_one")
    if not np.isfinite(added[list(names)].to_numpy()).all():
        raise ValueError("Missing historical blend sensitivities on matched test dates")
    gold = panel[TEST_ONLY].merge(daily[TEST_ONLY].drop_duplicates(), on=KEYS, validate="one_to_one")
    np.testing.assert_allclose(gold.loss_x, gold.loss_y, atol=1e-12, rtol=0)
    return added


def score_panel(panel, draws=2000, model="ViQBlend", comparisons=None, baseline="GJR"):
    """Score a matched test panel of model thresholds plus lag_vix and rank columns."""
    models = [name for name in panel if name not in (*TEST_ONLY, "lag_vix", "rank")]
    comparison_models = [name for name in (comparisons or models) if name != model]
    metrics, regimes, pairs, leaders, white = [], [], [], [], []
    for (market, alpha), group in panel.groupby(["market", "alpha"]):
        context = {"market": market, "alpha": alpha}
        group = group.sort_values("date")
        if not group.date.is_unique:
            raise ValueError("Duplicate dates in matched likelihood panel")
        y = group.loss.to_numpy()
        lag_vix = group.lag_vix.to_numpy()
        ranks = group["rank"].to_numpy()
        if not (np.isfinite(ranks).all() and np.all(lag_vix > 0)):
            raise ValueError("Diagnostics require valid forecast-origin VIX ranks")
        loss = {}
        for name in models:
            q = group[name].to_numpy()
            stats = coverage_metrics(y, q, alpha)
            dq_vix = augmented_dq(y, q, alpha, lag_vix, ranks)
            metrics.append({**context, "model_id": name, **stats, "dq_vix_p": dq_vix})
            loss[name] = pinball(y, q, alpha)
            for regime, mask in (("Low", ranks < .3), ("Middle", (ranks >= .3) & (ranks <= .8)),
                                 ("High", ranks > .8)):
                rows = regime_intervals(y > q, mask, draws=draws)
                if rows:
                    k, n = rows[0]["violations"], rows[0]["N"]
                    for row in rows:
                        regimes.append({**context, "model_id": name, "regime": regime,
                                        "exact_overbreach_p": binomtest(k, n, alpha, alternative="greater").pvalue,
                                        **row})
        scores = {name: float(value.mean()) for name, value in loss.items()}
        lead = min((name for name in scores if name != model), key=scores.get)
        leaders.append({**context, "candidate": model, "candidate_pinball": scores[model],
                        "leader": lead, "leader_pinball": scores[lead],
                        "candidate_reduction_pct": 100 * (1 - scores[model] / scores[lead])})
        for name in comparison_models:
            differences = loss[model] - loss[name]
            tests = predictive_ability(differences, ranks, lag_vix)
            for size in BLOCKS:
                pairs.append({**context, "candidate": model, "comparator": name, **tests,
                              "reduction_pct": 100 * (1 - scores[model] / scores[name]),
                              **block_bootstrap(differences, size, resamples=draws)})
        families = {"main_enhanced": models}
        original = tuple(model if name == "ViQBlend" else name for name in ORIGINAL_MODELS)
        if set(original).issubset(models):
            families["main_original"] = original
        for family, members in families.items():
            if baseline not in members or model not in members:
                continue
            # The panels can contain independent reproductions of one forecast path.
            candidates = [model]
            reference = group[baseline].to_numpy()
            for name in members:
                if name in (baseline, model):
                    continue
                q = group[name].to_numpy()
                if not np.allclose(q, reference, atol=1e-10, rtol=0) and not any(
                    np.allclose(q, group[selected].to_numpy(), atol=1e-10, rtol=0)
                    for selected in candidates
                ):
                    candidates.append(name)
            gains = np.column_stack([loss[baseline] - loss[name] for name in candidates])
            for size in BLOCKS:
                result = reality_check(gains, size, draws)
                white.append({**context, "family": family, "reference": baseline,
                              "entries": len(members), "distinct_tested_candidates": len(candidates),
                              "block_length": size, "best": candidates[result["best"]],
                              "best_gain": result["best_gain"], "family_p": result["family_p"],
                              "candidate": model, "candidate_adjusted_p":
                                  float(result["candidate_adjusted_p"][candidates.index(model)])})
    return {name: pd.DataFrame(rows) for name, rows in
            (("metrics", metrics), ("regimes", regimes), ("pairs", pairs), ("leaders", leaders),
             ("reality_check", white))}


def archive_reality_check(history_dir, draws=2000):
    """Compare distinct frozen forecast paths against a fixed asymmetric GARCH reference."""
    checksums = json.loads((RESULTS / "archive_verification.json").read_text())["archive_source_sha256"]
    pieces = []
    for relative, family in ARCHIVE_FAMILIES.items():
        source = history_dir / relative
        if hashlib.sha256(source.read_bytes()).hexdigest() != checksums[relative]:
            raise ValueError(f"Historical discovery archive checksum mismatch for {relative}")
        fields = [*TEST_ONLY, "model_id", "split", "predicted_var"]
        if family == "robustness":
            fields.append("variant")
        panel = read(source, usecols=fields).query("split == 'Test'")
        panel["model_id"] = family + "/" + panel.model_id
        if family == "robustness":
            panel["model_id"] += "/" + panel.variant
        pieces.append(panel)
    archive = pd.concat(pieces, ignore_index=True)
    blend = read(RESULTS / "daily_forecasts.csv").query("split == 'Test'")
    rows = []
    for (market, alpha), group in archive.groupby(["market", "alpha"]):
        context = {"market": market, "alpha": alpha}
        forecast = group.pivot(index="date", columns="model_id", values="predicted_var")
        selected = blend.loc[blend.market.eq(market) & blend.alpha.eq(alpha)].sort_values("date")
        if len(forecast.columns) != 104:
            raise ValueError("Expected 104 frozen models per setting")
        np.testing.assert_array_equal(forecast.index, selected.date)
        realized = group.pivot(index="date", columns="model_id", values="loss").to_numpy()
        y = selected.loss.to_numpy()
        np.testing.assert_allclose(realized, np.broadcast_to(y[:, None], realized.shape), atol=1e-12, rtol=0)
        reference = forecast.pop(ARCHIVE_GJR).to_numpy()
        q = {"ViQBlend_discovery": selected.predicted_var.to_numpy()}
        paths_seen = [reference]
        for name in forecast:
            path = forecast[name].to_numpy()
            if not any(np.allclose(path, prior, atol=1e-10, rtol=0) for prior in paths_seen):
                q[name] = path
                paths_seen.append(path)
        base_loss = pinball(y, reference, alpha)
        gains = np.column_stack([base_loss - pinball(y, value, alpha) for value in q.values()])
        for size in BLOCKS:
            result = reality_check(gains, size, draws)
            rows.append({**context, "family": "discovery_archive", "reference": ARCHIVE_GJR,
                         "entries": 104, "distinct_archived_paths": len(paths_seen),
                         "distinct_tested_candidates": len(q), "block_length": size,
                         "best": list(q)[result["best"]], "best_gain": result["best_gain"],
                         "family_p": result["family_p"], "candidate": "ViQBlend_discovery",
                         "candidate_adjusted_p": float(result["candidate_adjusted_p"][0])})
    return pd.DataFrame(rows)


def main(output, archive=None, blend=None, draws=2000, existing=None, aligned=None, legacy=None):
    output.mkdir(parents=True, exist_ok=True)
    if existing:
        panel, grid, daily = (read(existing / f"benchmark_{stem}.{suffix}") for stem, suffix in
                              (("panel", "csv.gz"), ("validation_grid", "csv"), ("daily", "csv.gz")))
        prior_blends = [name for name in ("equal_weight", "validation_pooled", "validation_market")
                        if name in panel]
        panel = panel.drop(columns=prior_blends)
    elif aligned is not None:
        panel, grid, daily = build_aligned(aligned)
    else:
        panel, grid, daily = build_historical()
    if blend is not None:
        panel = add_blends(panel, blend)
    if aligned is not None:
        duplicates = [old for old, new in ALIGNED_ALIASES.items() if old in panel and new in panel]
        panel = panel.drop(columns=duplicates).rename(columns=ALIGNED_ALIASES)
    if legacy is not None:
        panel = add_aligned_legacy(panel, legacy)
    focal = "ViQBlend-equal" if aligned is not None else "ViQBlend"
    results = score_panel(panel, draws=draws, model=focal)
    if archive is not None:
        results["reality_check"] = pd.concat([results["reality_check"], archive_reality_check(archive, draws)],
                                             ignore_index=True)
    for stem, table in {**results, "validation_grid": grid}.items():
        table.to_csv(output / f"benchmark_{stem}.csv", index=False, float_format="%.17g")
    for stem, table in (("panel", panel), ("daily", daily)):
        table.to_csv(output / f"benchmark_{stem}.csv.gz", index=False, float_format="%.17g",
                     compression={"method": "gzip", "mtime": 0})
    print(results["leaders"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, help="Optional folder holding an earlier forecast archive")
    parser.add_argument("--blend", type=Path, help="Optional daily blend sensitivities")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--existing", type=Path, help="Reuse benchmark forecasts and rerun diagnostics")
    parser.add_argument("--aligned", type=Path, help="Aligned split complete forecast directory")
    parser.add_argument("--legacy", type=Path, help="Optional freshly refitted aligned baseline-wide file")
    args = parser.parse_args()
    main(args.output, args.archive, args.blend, args.draws, args.existing, args.aligned, args.legacy)
