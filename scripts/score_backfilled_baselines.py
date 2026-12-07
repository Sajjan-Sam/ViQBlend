"""Compare the fixed blend with baselines on the NSE-backfilled history."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_metrics import block_bootstrap, coverage_metrics, pinball
from run_viqblend import ALPHAS, RESULTS, load_market

REFERENCE = RESULTS / "backfilled"
BASELINES = ROOT / "results/baselines"
STANDARD = [*(f"B{i}" for i in range(1, 9)), "R1", "R2", "R3", "R4", "TWC", "RWC"]
GJR = {"GJR": "robustness/GJR_base/GJR_GARCH_t_base", "GJR_R2": "robustness/R2/GJR_GARCH_t"}
MODELS = [*STANDARD, *GJR]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def scalar_adjustment(base, sigma, loss, alpha, rate):
    prediction = np.empty_like(base)
    state = 0.
    for t, (threshold, scale, outcome) in enumerate(zip(base, sigma, loss, strict=True)):
        prediction[t] = threshold + scale * state
        state += rate * (float(outcome > prediction[t]) - alpha)
    return prediction


def build_panel(india_runs):
    final = read(REFERENCE / "daily_forecasts.csv").query("split == 'Test'").copy()
    frozen = read(BASELINES / "baseline_daily_paths.csv.gz")
    qr = read(REFERENCE / "inputs/R4.csv")
    india, history, index = load_market("India", qr, ROOT / "data/expanded/processed", REFERENCE / "inputs")
    is_test = history.Split.eq("Test").to_numpy()
    is_validation = history.Split.eq("Validation").to_numpy()
    loss = history.Loss.to_numpy()
    frames, settings = [], {}
    for alpha in ALPHAS:
        run = india_runs / str(alpha) / "results"
        run_settings = json.loads((run / "India_settings.json").read_text())["selected"][str(alpha)]
        failure_list = json.loads((run / "India_failures.json").read_text())
        if failure_list:
            raise ValueError(f"Unsuccessful India baseline fits at alpha={alpha}: {failure_list}")
        archived = read(run / "India_daily_forecasts.csv")
        archived = archived.loc[archived.split.eq("Test") & archived.model_id.isin(STANDARD)]
        india_final = final.loc[final.market.eq("India") & final.alpha.eq(alpha)]
        wide = archived.pivot(index="date", columns="model_id", values="predicted_var")
        if not wide.index.equals(pd.Index(india_final.date, name="date")) or set(wide) != set(STANDARD):
            raise ValueError("Incomplete India baseline forecast panel")
        targets = archived.pivot(index="date", columns="model_id", values="loss")
        np.testing.assert_allclose(targets, np.repeat(india_final.loss.to_numpy()[:, None], len(STANDARD), axis=1),
                                   rtol=0, atol=1e-12)

        # Use the same independently refitted regression path as ViQBlend.
        wide["R4"] = history[f"qr_{alpha}"].to_numpy()[is_test]
        q = india[f"gjr_base_var_{alpha}"].to_numpy()[index]
        sigma = india.gjr_sigma.to_numpy()[index]
        validation_loss = loss[is_validation]
        trials = [(rate, scalar_adjustment(q, sigma, loss, alpha, rate)) for rate in (.025, .05, .1, .2)]
        rate, adjusted = min(trials, key=lambda row: pinball(validation_loss, row[1][is_validation], alpha).mean())
        wide["GJR"], wide["GJR_R2"] = q[is_test], adjusted[is_test]
        wide["market"], wide["alpha"] = "India", alpha
        wide["loss"], wide["ViQBlend"] = india_final.loss.to_numpy(), india_final.predicted_var.to_numpy()
        frames.append(wide.reset_index())
        settings[str(alpha)] = {
            **{model: run_settings[model] for model in STANDARD},
            "GJR": {"asymmetric": True, "distribution": "Student-t", "refit": 21},
            "GJR_R2": {"eta": rate, "gamma": 0.},
        }

    us_sources = {**{f"original/{model}": model for model in STANDARD}, **{v: k for k, v in GJR.items()}}
    cols = ["market", "alpha", "date", "loss", "VTAG_E_final"]
    us = frozen.loc[frozen.market.eq("US"), cols + list(us_sources)].rename(
        columns={**us_sources, "VTAG_E_final": "ViQBlend"})
    frames.append(us)
    return pd.concat(frames, ignore_index=True)[["market", "alpha", "date", "loss", "ViQBlend", *MODELS]], settings


def score(panel):
    metrics, intervals, leaders = [], [], []
    for (market, alpha), rows in panel.groupby(["market", "alpha"]):
        rows = rows.sort_values("date")
        loss = rows.loss.to_numpy()
        model_score = pinball(loss, rows.ViQBlend.to_numpy(), alpha)
        scores = {}
        for model in MODELS:
            threshold = rows[model].to_numpy()
            stats = coverage_metrics(loss, threshold, alpha)
            metrics.append({"market": market, "alpha": alpha, "model_id": model, **stats})
            scores[model] = stats["quantile_loss"]
            delta = model_score - pinball(loss, threshold, alpha)
            for size in (10, 20, 40):
                intervals.append({"market": market, "alpha": alpha, "model_id": model,
                                  **block_bootstrap(delta, block_length=size)})
        best = min(scores, key=scores.get)
        model_loss = float(model_score.mean())
        leaders.append({"market": market, "alpha": alpha, "baseline": best,
                        "ViQBlend_pinball": model_loss, "baseline_pinball": scores[best],
                        "reduction_pct": 100 * (1 - model_loss / scores[best]),
                        "ViQBlend_breaches": int(rows.loss.gt(rows.ViQBlend).sum()),
                        "baseline_breaches": int(rows.loss.gt(rows[best]).sum()),
                        "ViQBlend_rank": 1 + sum(x < model_loss for x in scores.values())})
    return map(pd.DataFrame, (metrics, intervals, leaders))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("india_runs", type=Path, help="Directory with legacy replay inputs by alpha")
    parser.add_argument("output", type=Path, help="New baseline output directory")
    args = parser.parse_args()
    daily, settings = build_panel(args.india_runs)
    stats, pairs, leaders = score(daily)
    args.output.mkdir(parents=True, exist_ok=False)
    daily.to_csv(args.output / "daily_paths.csv.gz", index=False, float_format="%.17g",
                 compression={"method": "gzip", "mtime": 0})
    for name, frame in (("main_metrics", stats), ("paired_intervals", pairs), ("leaders", leaders)):
        frame.to_csv(args.output / f"{name}.csv", index=False, float_format="%.17g")
    (args.output / "India_baseline_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(leaders.to_string(index=False))
