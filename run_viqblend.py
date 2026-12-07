"""Replay the frozen ViQBlend experiment using archived GARCH fits and R4 paths."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from causal_forecasts import forecast_fingerprint, replay_garch_forecasts
from experiment_metrics import coverage_metrics, pinball
from viqblend import component_forecasts, diversified_tail_blend

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/viqblend"
INPUTS = RESULTS / "inputs"
ALPHAS = (.05, .01)


def load_market(market, regression, processed, inputs):
    raw_path = processed / f"{market}_Final.csv"
    raw = pd.read_csv(raw_path, float_precision="round_trip")
    eligible_path = inputs / f"{market}_eligible_inputs.csv"
    eligible = pd.read_csv(eligible_path, float_precision="round_trip")
    for dates in (raw.Date, eligible.Date):
        parsed = pd.to_datetime(dates, errors="raise")
        if parsed.isna().any() or not parsed.is_unique or not parsed.is_monotonic_increasing:
            raise ValueError("Dates must be finite, unique and chronological")
    indices = pd.Index(raw.Date).get_indexer(eligible.Date)
    if (indices < 0).any() or not np.all(np.diff(indices) == 1):
        raise ValueError("Expected contiguous eligible history")
    np.testing.assert_allclose(raw.iloc[indices].Loss, eligible.Loss, atol=1e-12, rtol=1e-12)
    for tag, suffix, asymmetric in (("garch", "base", False), ("gjr", "base_21_1", True)):
        forecast_path = INPUTS / f"{market}_{suffix}{'_forecasts' if tag == 'garch' else ''}.csv"
        audit_path = INPUTS / f"{market}_{suffix}{'_audit' if tag == 'garch' else ''}.json"
        f = pd.read_csv(forecast_path, float_precision="round_trip")
        audit = json.loads(audit_path.read_text())
        dated = raw.assign(Date=pd.to_datetime(raw.Date))
        if audit["input_fingerprint"] != forecast_fingerprint(dated, "garch", 21, asymmetric):
            raise ValueError(f"Stale {tag} archive")
        replayed = replay_garch_forecasts(dated, audit)
        numeric = ["mu", "sigma", "nu", "fit_n", *(f"base_var_{a}" for a in ALPHAS)]
        np.testing.assert_allclose(f[numeric], replayed[numeric], atol=1e-11, rtol=1e-11)
        if tag == "garch":
            np.testing.assert_allclose(f.iloc[indices][numeric], eligible[numeric],
                                       atol=1e-11, rtol=1e-11)
        raw = pd.concat([raw, f[numeric].add_prefix(f"{tag}_")], axis=1)
    qr = regression[regression.market.eq(market)]
    for alpha in ALPHAS:
        rows = qr[qr.alpha.eq(alpha)].set_index("date")
        if not rows.index.equals(pd.Index(eligible.Date, name="date")):
            raise ValueError("R4 date alignment error")
        eligible[f"qr_{alpha}"] = rows.predicted_var.to_numpy()
    return raw, eligible, indices


def replay(output, reference=RESULTS):
    settings = json.loads((reference / "settings.json").read_text())
    processed = ROOT / settings.get("processed_dir", "data/processed")
    inputs = reference / "inputs"
    for file, expected in settings["inputs_sha256"].items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input changed: {file}")

    regression = pd.read_csv(inputs / "R4.csv", float_precision="round_trip")
    frames, metrics, regimes, ablations = [], [], [], []
    for market, constants in settings["warm_up"].items():
        raw, eligible, indices = load_market(market, regression, processed, inputs)
        params = {**constants, "rate": settings["adaptive_rate"], "share": settings["adaptive_share"]}
        test = eligible.Split.eq("Test").to_numpy()
        test_start = np.flatnonzero(test)[0]
        components = {}
        blended = []
        for alpha in ALPHAS:
            parts = component_forecasts(raw, eligible, indices, alpha, **params)
            prefix_indices = indices[:test_start]
            prefix = component_forecasts(raw.iloc[:prefix_indices[-1] + 1],
                                         eligible.iloc[:test_start], prefix_indices, alpha, **params)
            np.testing.assert_allclose(parts[:test_start], prefix, atol=1e-12, rtol=0)
            components[alpha] = parts
            blended.append(diversified_tail_blend(*parts.T, alpha))

        unordered = np.column_stack(blended)
        ordered = np.sort(unordered, axis=1)
        loss = eligible.Loss.to_numpy()
        for index, alpha in enumerate(ALPHAS):
            forecasts = ordered[:, index]
            frame = pd.DataFrame({
                "market": market, "alpha": alpha, "model_id": settings["model"], "date": eligible.Date,
                "split": eligible.Split, "loss": loss, "predicted_var_unordered": unordered[:, index],
                "predicted_var": forecasts,
            })
            frames.append(frame)
            panel = {"market": market, "alpha": alpha}
            metrics.append({**panel, "model_id": settings["model"], **coverage_metrics(loss[test], forecasts[test], alpha)})
            for regime, rows in frame.loc[test].groupby(eligible.Forecast_Origin_Regime, sort=True):
                regimes.append({**panel, "origin_regime": regime,
                                **coverage_metrics(rows.loss, rows.predicted_var, alpha, consecutive=False)})
        for column, label in enumerate(settings["component_order"]):
            reduced = []
            keep = np.arange(len(settings["component_order"])) != column
            for alpha in ALPHAS:
                weights = np.array(settings["weights"][str(alpha)])[keep]
                reduced.append(components[alpha][:, keep] @ (weights / weights.sum()))
            reduced = np.sort(np.column_stack(reduced), axis=1)
            for index, alpha in enumerate(ALPHAS):
                full_score = pinball(loss[test], ordered[test, index], alpha).mean()
                reduced_score = pinball(loss[test], reduced[test, index], alpha).mean()
                ablations.append({"market": market, "alpha": alpha, "removed": label,
                                  "full_pinball": full_score, "reduced_pinball": reduced_score,
                                  "reduced_minus_full": reduced_score - full_score})

    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("daily_forecasts", pd.concat(frames, ignore_index=True)), ("main_metrics", metrics),
                       ("origin_regime_metrics", regimes), ("component_removal", ablations)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--reference", type=Path, default=RESULTS / "backfilled",
                        help="Directory containing replay settings and inputs")
    options = parser.parse_args()
    replay(options.output, options.reference)
