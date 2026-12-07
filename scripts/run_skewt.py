"""Fit skewed Student-t GJR-GARCH and score the existing aligned India/US panel.

From the repository root, run with the pinned Python environment:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/python /path/to/run_skewt.py /path/to/new_results
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import warnings

import arch
from arch import arch_model
import numpy as np
import pandas as pd
import scipy


MARKETS = ("India", "US")
ALPHAS = (.05, .01)
MIN_HISTORY = 504
REFIT = 21
FIT_ITERATIONS = (1000, 5000)
GJR_SKEWT = "GJR_skewt"
MODELS = ("ViQBlend-validation-pooled", "GJR", GJR_SKEWT)
KEYS = ["market", "alpha", "date"]
MODEL_LABELS = {
    "ViQBlend-validation-pooled": "ViQBlend (pooled validation)",
    "GJR": "Student-t GJR-GARCH",
    GJR_SKEWT: "Skewed Student-t GJR-GARCH",
}


def fit_skewt(data):
    """Use an expanding fit and one-step GJR recursion on completed sessions."""
    returns = data.Return.to_numpy(float)
    dates = pd.to_datetime(data.Date)
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Forecast dates must be strictly increasing")
    if not np.isfinite(returns[1:]).all() or not np.isnan(returns[0]):
        raise ValueError("Only the first session may lack a return")

    fit_audit = []
    columns = ["mu", "sigma", "eta", "skewness", "fit_last_date", "fit_n",
               *(f"var_{alpha}" for alpha in ALPHAS)]
    records = []
    for i in range(MIN_HISTORY + 1, len(returns)):
        if (i - MIN_HISTORY - 1) % REFIT == 0:
            history = returns[1:i]
            model = arch_model(history, mean="Constant", vol="GARCH", p=1, o=1, q=1,
                               dist="skewt", rescale=False)
            attempts = []
            for maxiter in FIT_ITERATIONS:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = model.fit(disp="off", show_warning=True, options={"maxiter": maxiter})
                attempts.append({"maxiter": maxiter, "convergence_flag": fit.convergence_flag,
                                 "message": str(fit.optimization_result.message),
                                 "warnings": [str(warning.message) for warning in caught]})
                if fit.convergence_flag == 0:
                    break
            if fit.convergence_flag != 0:
                raise RuntimeError(f"Skewed Student-t GJR failed to converge at {dates.iloc[i].date()}")
            params = fit.params.to_dict()
            variance = float(fit.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
            quantiles = model.distribution.ppf(ALPHAS, [params["eta"], params["lambda"]])
            fit_last_date = str(dates.iloc[i - 1].date())
            fit_n = len(history)
            fit_audit.append({"date": str(dates.iloc[i].date()), "fit_last_date": fit_last_date,
                              "fit_n": fit_n, "params": params, "optimization": attempts})
        else:
            residual = returns[i - 1] - params["mu"]
            variance = float(params["omega"] + params["alpha[1]"] * residual**2
                             + params["beta[1]"] * variance
                             + params["gamma[1]"] * residual**2 * (residual < 0))
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(f"Invalid forecast variance at {dates.iloc[i].date()}")
        sigma = np.sqrt(variance)
        loss_thresholds = -params["mu"] - sigma * quantiles
        records.append((params["mu"], sigma, params["eta"], params["lambda"], fit_last_date,
                        fit_n, *loss_thresholds))

    forecast = pd.DataFrame(records, columns=columns, index=data.index[MIN_HISTORY + 1:])
    return forecast.reindex(data.index), fit_audit


def save_csv(data, path):
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    data.to_csv(path, index=False, float_format="%.17g", compression=compression)


def run(workspace, output):
    start = perf_counter()
    sys.path[:0] = [str(workspace), str(workspace / "scripts")]
    from causal_forecasts import replay_garch_forecasts
    from extra_checks import score, verify_scores

    aligned = workspace / "results" / "evaluation" / "aligned"
    input_files = [
        aligned / "benchmark_panel.csv.gz", aligned / "benchmark_metrics.csv",
        aligned / "weights.json", aligned / "split_counts.csv",
    ]
    panel = pd.read_csv(input_files[0], float_precision="round_trip")
    archived = pd.read_csv(input_files[1], float_precision="round_trip")
    counts = pd.read_csv(input_files[3]).set_index(["market", "split"])
    daily_outputs = []
    fit_records = {}

    for market in MARKETS:
        processed = aligned / "processed" / f"{market}_Final.csv"
        gjr_archive = aligned / f"{market}_gjr_audit.json"
        input_files.extend((processed, gjr_archive))
        data = pd.read_csv(processed, float_precision="round_trip", dtype={"Date": str})
        test = data.Split.eq("Test")
        if test.sum() != counts.loc[(market, "Test"), "returns"]:
            raise ValueError(f"Unexpected test count for {market}")

        market_start = perf_counter()
        skew, records = fit_skewt(data)
        elapsed = perf_counter() - market_start
        replay = replay_garch_forecasts(data, json.loads(gjr_archive.read_text()))
        skew_dates = [(row["date"], row["fit_last_date"], row["fit_n"]) for row in records]
        gjr_fits = json.loads(gjr_archive.read_text())["fits"]
        gjr_dates = [(row["date"], row["fit_last_date"], row["fit_n"]) for row in gjr_fits]
        if skew_dates != gjr_dates:
            raise ValueError(f"Refit schedule differs from Student-t GJR for {market}")
        if not np.isfinite(skew.loc[test, ["sigma", "eta", "skewness", "var_0.05", "var_0.01"]]).all().all():
            raise ValueError(f"Nonfinite skewed-t test results for {market}")
        if (skew.loc[test, "var_0.05"] > skew.loc[test, "var_0.01"]).any():
            raise ValueError(f"Crossing skewed-t VaR thresholds for {market}")

        dates = data.loc[test, "Date"]
        np.testing.assert_array_equal(data.loc[test, "Forecast_Origin_Date"], data.Date.shift(1)[test])
        if not (skew.loc[test, "fit_last_date"] <= data.loc[test, "Forecast_Origin_Date"]).all():
            raise ValueError(f"A fitted parameter uses test returns after its forecast origin in {market}")

        for alpha in ALPHAS:
            original = panel.loc[panel.market.eq(market) & panel.alpha.eq(alpha)].sort_values("date")
            np.testing.assert_array_equal(dates, original.date)
            np.testing.assert_array_equal(data.loc[test, "Loss"], original.loss)
            np.testing.assert_allclose(replay.loc[test, f"base_var_{alpha}"], original.GJR, rtol=0, atol=1e-12)
            daily_outputs.append(pd.DataFrame({
                "market": market, "alpha": alpha, "date": dates, "loss": data.loc[test, "Loss"],
                GJR_SKEWT: skew.loc[test, f"var_{alpha}"],
                "forecast_origin_date": data.loc[test, "Forecast_Origin_Date"],
                **{name: skew.loc[test, name] for name in
                   ("fit_last_date", "fit_n", "mu", "sigma", "eta", "skewness")},
            }))
        retries = sum(len(record["optimization"]) > 1 for record in records)
        fit_records[market] = {
            "fits": records, "fit_count": len(records), "optimizer_retries": retries,
            "test_sessions": int(test.sum()), "fit_runtime_seconds": elapsed,
        }
        print(f"{market} | {len(records)} fits in {elapsed:.2f}s | {retries} retries", flush=True)

    daily = pd.concat(daily_outputs, ignore_index=True)
    reference = panel.merge(daily[[*KEYS, GJR_SKEWT]], on=KEYS, how="outer", validate="one_to_one")
    if len(reference) != len(panel) or len(reference) != len(daily) or not np.isfinite(reference[GJR_SKEWT]).all():
        raise ValueError("The new skewed-t forecast does not match every archived test key")
    metrics = score(reference)
    verify_scores(metrics.loc[metrics.model_id.ne(GJR_SKEWT)], archived)
    groups = metrics.groupby(["market", "alpha"])
    metrics["pinball_rank_all_43"] = groups.quantile_loss.rank(method="min").astype(int)
    metrics["models_scored"] = groups.model_id.transform("size")
    if not metrics.models_scored.eq(43).all():
        raise ValueError("Expected 42 archived models plus skewed-t in each evaluation cell")
    leaders = metrics.loc[metrics.pinball_rank_all_43.eq(1), ["market", "alpha", "model_id", "quantile_loss"]]
    leaders = leaders.rename(columns={"model_id": "best_model_all_43", "quantile_loss": "best_pinball_all_43"})
    selected = metrics.loc[metrics.model_id.isin(MODELS)].merge(leaders, on=["market", "alpha"],
                                                              validate="many_to_one")
    selected.insert(3, "model", selected.model_id.map(MODEL_LABELS))
    selected.insert(2, "var_level_pct", (100 * (1 - selected.alpha)).round().astype(int))

    output.mkdir(parents=True, exist_ok=False)
    save_csv(daily, output / "matched_skewt_test_forecasts.csv.gz")
    save_csv(metrics.sort_values(["market", "alpha", "pinball_rank_all_43"]), output / "aligned_all_43_metrics.csv")
    save_csv(selected, output / "matched_skewt_results.csv")
    audit = {
        "model": {"mean": "Constant", "vol": "GARCH", "p": 1, "o": 1, "q": 1,
                  "dist": "skewt", "rescale": False, "source_units": "percent log returns"},
        "forecast": {"minimum_observations": MIN_HISTORY, "refit_every_sessions": REFIT,
                     "fit_window": "expanding", "tail": "loss VaR = -mu - sigma * skewt.ppf(alpha)",
                     "between_refits": "One-step GJR variance updated using the immediately prior return"},
        "optimizer": {"engine": "arch default SLSQP", "iteration_limits_by_attempt": FIT_ITERATIONS,
                      "retry_policy": "Retry only nonzero convergence codes, then stop on failure"},
        "versions": {"python": platform.python_version(), "arch": arch.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
        "input_sha256": {str(path.relative_to(workspace)): sha256(path.read_bytes()).hexdigest()
                         for path in input_files},
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "checks": ["Forecast dates and realized losses exactly match the archived panel",
                   "Skewed Student-t and archived symmetric Student-t GJR refit schedules exactly match",
                   "Symmetric Student-t GJR archived parameter replay matches benchmark panel",
                   "All archived score rows replay with absolute tolerance 1e-11",
                   "Both skewed Student-t tail levels are finite and noncrossing on all test sessions"],
        "markets": fit_records,
        "runtime_seconds": perf_counter() - start,
    }
    (output / "matched_skewt_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(selected[["market", "alpha", "model_id", "N", "violations", "quantile_loss",
                    "pinball_rank_all_43"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workspace", default=Path.cwd(), type=Path)
    args = parser.parse_args()
    run(args.workspace.resolve(), args.output.resolve())
