"""Verify frozen data hashes, replay ViQBlend, and rescore archived baselines."""

import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_metrics import coverage_metrics
from prepare_backfilled_data import checked_recovery
from run_viqblend import replay
from score_backfilled_baselines import score

FINAL = ROOT / "results/viqblend"
BASELINES = ROOT / "results/baselines"


def verify_market_data():
    reports = ROOT / "data/reports"
    inputs = json.loads((reports / "source_manifest.json").read_text())
    recovery = json.loads((reports / "nse_gap_sources.json").read_text())
    for item in inputs + recovery:
        path = ROOT / item["file"]
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != item["sha256"]:
            raise ValueError(f"Raw input changed: {path}")
        if "bytes" in item and len(payload) != item["bytes"]:
            raise ValueError(f"Raw input size changed: {path}")
    for item in recovery:
        with (ROOT / item["file"]).open(newline="", encoding="utf-8-sig") as source:
            rows = ({key.strip(): value for key, value in row.items() if key is not None}
                    for row in csv.DictReader(source))
            row, = [row for row in rows if row.get("Index Name", "").strip().casefold() == "india vix"]
        if float(row["Closing Index Value"].replace(",", "")) != item["VIX"]:
            raise ValueError(f"VIX manifest value changed: {item['Date']}")
    print(f"Verified {len(inputs)} market snapshots and {len(recovery)} raw NSE recoveries")


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def verify_baselines(forecasts):
    keys = ["market", "alpha", "date"]
    daily = read(BASELINES / "baseline_daily_paths.csv.gz")
    metrics = read(BASELINES / "baseline_coverage_metrics.csv").set_index(["market", "alpha", "model_id"])
    test = forecasts.loc[forecasts.split.eq("Test")].set_index(keys).sort_index()
    panel = daily.set_index(keys).sort_index()
    if not panel.index.is_unique or not panel.index.equals(test.index):
        raise ValueError("Baseline and ViQBlend test dates differ")
    np.testing.assert_array_equal(test.loss, panel.loss)
    np.testing.assert_allclose(test.predicted_var, panel.VTAG_E_final, rtol=0, atol=4e-15)
    model_columns = panel.columns.difference(["loss", "VTAG_E_final"])
    if len(model_columns) != 58 or len(metrics) != 4 * len(model_columns):
        raise ValueError("Baseline panel is incomplete")
    for (market, alpha), rows in panel.groupby(level=["market", "alpha"]):
        for model in model_columns:
            actual = coverage_metrics(rows.loss.to_numpy(), rows[model].to_numpy(), alpha)
            saved = metrics.loc[market, alpha, model]
            np.testing.assert_allclose(pd.Series(actual)[saved.index].to_numpy(float),
                                       saved.to_numpy(float), rtol=0, atol=1e-12)
    print(f"Rescored {len(metrics)} baseline rows on {len(panel)} matched market-level dates")


def verify_backfilled_baselines(forecasts):
    baseline = BASELINES / "backfilled"
    panel = read(baseline / "daily_paths.csv.gz")
    keys = ["market", "alpha", "date"]
    actual = forecasts.loc[forecasts.split.eq("Test")].set_index(keys).sort_index()
    reference = panel.set_index(keys).sort_index()
    if not reference.index.is_unique or not actual.index.equals(reference.index):
        raise ValueError("Backfilled baseline dates differ from ViQBlend")
    np.testing.assert_array_equal(actual.loss, reference.loss)
    np.testing.assert_array_equal(actual.predicted_var, reference.ViQBlend)
    for filename, result in zip(("main_metrics", "paired_intervals", "leaders"), score(panel), strict=True):
        pd.testing.assert_frame_equal(result, read(baseline / f"{filename}.csv"), check_exact=True)
    print(f"Rescored 64 backfilled baseline rows on {len(panel)} matched market-level dates")


def verify():
    verify_market_data()
    print(f"Verified {len(checked_recovery())} additional official NSE closes")
    with TemporaryDirectory() as tmp:
        for name, reference, verify_panel in (
                ("discovery", FINAL, verify_baselines),
                ("backfilled", FINAL / "backfilled", verify_backfilled_baselines)):
            output = Path(tmp) / name
            replay(output, reference)
            for path in output.glob("*.csv"):
                pd.testing.assert_frame_equal(read(path), read(reference / path.name), check_exact=True)
            forecasts = read(output / "daily_forecasts.csv")
            print(f"Reproduced {len(forecasts)} {name} ViQBlend forecasts and all score, regime and ablation rows")
            verify_panel(forecasts)


if __name__ == "__main__":
    verify()
