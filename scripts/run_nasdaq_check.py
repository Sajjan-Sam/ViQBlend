"""Rerun the Nasdaq-100 / VXN external check and compare it with the stored results."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def max_difference(actual, reference, keys):
    values = [column for column in reference.select_dtypes("number") if column not in keys]
    actual = actual.set_index(keys).sort_index()
    reference = reference.set_index(keys).sort_index()
    pd.testing.assert_index_equal(actual.index, reference.index)
    np.testing.assert_allclose(actual[values], reference[values], rtol=0, atol=1e-11, equal_nan=True)
    return float(np.nanmax(np.abs(actual[values] - reference[values])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-directory", type=Path, help="Use a full raw-input replay already generated")
    args = parser.parse_args()
    root = args.workspace.resolve()
    output = args.output.resolve()
    sys.path[:0] = [str(root / "scripts"), str(root)]
    import extra_checks as checks
    from evaluate_benchmarks import KEYS, read
    from run_splits import materialize

    output.mkdir(parents=True, exist_ok=False)
    original = root / "results/evaluation"
    frozen = root / "results/extra_checks"
    replay = args.replay_directory or output / "raw_replay"
    replay = replay.resolve()
    if args.replay_directory is None:
        materialize("nasdaq", replay, original / "aligned/weights.json")

    with TemporaryDirectory(prefix="viqblend_nasdaq_inputs_") as folder:
        evaluation = Path(folder)
        (evaluation / "nasdaq_holdout").symlink_to(replay, target_is_directory=True)
        (evaluation / "aligned").symlink_to(original / "aligned", target_is_directory=True)
        checks.EVALUATION, checks.OUT = evaluation, output
        checks.nasdaq()

    raw = read(replay / "Nasdaq100_components.csv.gz")
    dates = pd.to_datetime(raw.Date)
    origins = pd.to_datetime(raw.Forecast_Origin_Date)
    pd.testing.assert_series_equal(origins, dates.shift(1), check_names=False)
    pd.testing.assert_series_equal(raw.VIX_Lag1, raw.VIX.shift(1), check_names=False)
    pd.testing.assert_series_equal(raw.VIX_Percentile_Lag1, raw.VIX_Percentile.shift(1), check_names=False)
    daily = read(replay / "daily_forecasts.csv.gz")
    archive = read(original / "nasdaq_holdout/daily_forecasts.csv.gz")
    daily_max_diff = max_difference(daily, archive, [*KEYS, "model_id"])
    state = raw[["Date", "Forecast_Origin_Date", "Forecast_Origin_Regime"]].rename(columns={
        "Date": "date", "Forecast_Origin_Date": "forecast_origin_date",
        "Forecast_Origin_Regime": "forecast_origin_regime",
    })
    base = checks.wide_forecasts(daily, raw).merge(state, on="date", validate="many_to_one")
    extras = read(output / "nasdaq_shared_input_forecasts.csv.gz")
    archive_extras = read(frozen / "nasdaq_shared_input_forecasts.csv.gz")
    extended_max_diff = max_difference(extras, archive_extras, KEYS)
    test_extras = extras.loc[extras.split.eq("Test")].drop(columns="split")
    panel = base.merge(test_extras, on=KEYS, how="outer", suffixes=("", "_extra"),
                       indicator=True, validate="one_to_one")
    assert panel["_merge"].eq("both").all()
    np.testing.assert_array_equal(panel.loss, panel.loss_extra)
    panel = panel.drop(columns=["_merge", "loss_extra"])
    first, last = "2020-01-02", "2025-12-31"
    expected = raw.loc[raw.Split.eq("Test"), "Date"].to_numpy()
    assert len(expected) == 1508 and expected[0] == first and expected[-1] == last
    models = checks.read(output / "nasdaq_all_metrics.csv").model_id.unique()
    for _, rows in panel.sort_values("date").groupby("alpha"):
        np.testing.assert_array_equal(rows.date, expected)
        assert rows.forecast_origin_date.lt(rows.date).all()
        assert np.isfinite(rows[models].to_numpy()).all()
    checks.save(panel, "nasdaq_test_forecasts.csv.gz")

    table_file = "nasdaq_metrics_with_shared_input.csv"
    table = read(output / table_file)
    reference_max_diff = max_difference(table, read(frozen / table_file), ["market", "alpha", "model_id"])
    pd.testing.assert_frame_equal(read(output / "nasdaq_shared_input_settings.csv"),
                                  read(frozen / "nasdaq_shared_input_settings.csv"))
    table = table.sort_values(["alpha", "quantile_loss", "model_id"], ascending=[False, True, True])
    table["pinball_rank"] = table.groupby("alpha").quantile_loss.rank(method="min").astype(int)
    checks.save(table, table_file)

    fit_summary = {}
    for name in ("garch", "gjr", "qr_0.05", "qr_0.01"):
        audit_path = replay / f"Nasdaq100_{name}_audit.json"
        fits = json.loads(audit_path.read_text())["fits"]
        assert all(fit["fit_last_date"] < fit["date"] for fit in fits)
        assert all(fit.get("convergence_flag", 0) == 0 for fit in fits)
        fit_summary[name] = {
            "refits": len(fits), "first_fit": fits[0]["date"], "last_fit": fits[-1]["date"],
            "strictly_historical_fit_cutoffs": True,
            "quantile_linear_program_fallbacks": sum(fit.get("solver") == "linear_program" for fit in fits),
        }

    split_counts = read(replay / "split_counts.csv")
    for name in ("split_counts.csv", "weights.json", "warmups.json"):
        shutil.copyfile(replay / name, output / f"nasdaq_{name}")
    audit = {
        "first_test_session": first, "last_test_session": last, "test_sessions_per_alpha": len(expected),
        "initialization_sessions": int(split_counts.loc[split_counts.split.eq("Train"), "closes"].item()),
        "validation_sessions": int(split_counts.loc[split_counts.split.eq("Validation"), "closes"].item()),
        "eligibility_and_alignment": "All table models have one finite forecast per common test date and alpha.",
        "vxn_source_cutoff": "Prior Nasdaq trading session close on all test dates.",
        "validation_policy": "Fixed blend weights from pooled India and S&P 500 validation. ECI/LQT settings from aligned S&P 500 validation. IV-CAViaR specification fixed. Historical retrospective comparator extension.",
        "checked_against_archives": {
            "daily_max_abs_difference": daily_max_diff,
            "extension_daily_max_abs_difference": extended_max_diff,
            "extended_table_numeric_max_abs_difference": reference_max_diff,
        },
        "archive_parity_absolute_tolerance": 1e-11,
        "input_sha256": {
            str(path.relative_to(root)): digest(path) for path in (
                root / "data/sources/nasdaq100.csv",
                root / "data/sources/vxn.csv",
                original / "aligned/weights.json",
                original / "aligned/benchmark_validation_grid.csv",
            )
        },
        "refit_timing": fit_summary,
    }
    (output / "nasdaq_replay_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(table[["alpha", "pinball_rank", "model_id", "N", "violations", "quantile_loss"]].to_string(index=False))


if __name__ == "__main__":
    main()
