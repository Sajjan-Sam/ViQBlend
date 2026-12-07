"""Rebuild ViQBlend inputs after extending the Indian VIX training history."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causal_forecasts import forecast_fingerprint, quantile_regression_forecasts
from run_viqblend import ALPHAS, INPUTS, RESULTS

PROCESSED = ROOT / "data/expanded/processed"


def read(path, **options):
    return pd.read_csv(path, float_precision="round_trip", **options)


def fresh_india_inputs(inputs):
    raw = read(PROCESSED / "India_Final.csv", parse_dates=["Date"])
    garch = read(INPUTS / "India_base_forecasts.csv")
    with (INPUTS / "India_base_audit.json").open() as source:
        archive_hash = json.load(source)["input_fingerprint"]
    if forecast_fingerprint(raw, "garch") != archive_hash:
        raise ValueError("Reusing GARCH fits requires unchanged return inputs")

    data = pd.concat([raw, garch], axis=1)
    data["RV_Percentile"] = data.RV_21.rolling(252, min_periods=252).apply(
        lambda window: np.mean(window <= window[-1]), raw=True)
    valid = data[["sigma", "VIX_Percentile_Lag1", "RV_Percentile", "Loss"]].notna().all(axis=1)
    eligible = data.loc[valid].copy()
    if not np.all(np.diff(eligible.index) == 1):
        raise ValueError("The expanded eligible history must be contiguous")
    warm = eligible.Split.eq("Train")
    if warm.sum() != 1482:
        raise ValueError("Unexpected number of expanded India warm-up dates")
    eligible.to_csv(inputs / "India_eligible_inputs.csv", index=False, date_format="%Y-%m-%d",
                    float_format="%.17g")

    paths = []
    for alpha in ALPHAS:
        # Refit on expanding history, with the original 21-session cadence.
        forecasts, audit = quantile_regression_forecasts(raw, alpha)
        (inputs / f"India_R4_{alpha}_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        paths.append(pd.DataFrame({"market": "India", "date": eligible.Date.dt.strftime("%Y-%m-%d"),
                                   "alpha": alpha, "predicted_var": forecasts[eligible.index]}))
    return pd.concat(paths, ignore_index=True), {
        "centre": float(eligible.loc[warm, "VIX_Percentile_Lag1"].mean()),
        "s0": float(eligible.loc[warm, "sigma"].mean()),
    }


def prepare(output):
    if not output.resolve().is_relative_to(ROOT):
        raise ValueError("Put the backfilled replay reference within the workspace")
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    qr, warm = fresh_india_inputs(inputs)
    regression = read(INPUTS / "R4.csv")
    pd.concat([qr, regression.loc[regression.market.eq("US")]], ignore_index=True).to_csv(
        inputs / "R4.csv", index=False, float_format="%.17g")
    shutil.copy2(INPUTS / "US_eligible_inputs.csv", inputs)
    settings = json.loads((RESULTS / "settings.json").read_text())
    settings["warm_up"]["India"] = warm
    settings["processed_dir"] = PROCESSED.relative_to(ROOT).as_posix()
    settings["purpose"] = "Sensitivity replay with official India VIX backfill; ViQBlend weights unchanged"
    settings.pop("reference_forecasts_sha256")
    settings["US_R4_archive_source_sha256"] = settings.pop("R4_archive_source_sha256")
    settings["inputs_sha256"] = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted([*inputs.iterdir(), *INPUTS.glob("*_base*"), *PROCESSED.glob("*_Final.csv")])
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New reference directory under the workspace")
    prepare(parser.parse_args().output.resolve())
