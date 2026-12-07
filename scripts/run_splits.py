"""Audit source closes and refit the blend on original or matched date splits."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack

from prepare_backfilled_data import checked_recovery
from prepare_data import ROOT, END, normalise

sys.path.insert(0, str(ROOT))
from causal_forecasts import garch_forecasts, quantile_regression_forecasts
from experiment_metrics import coverage_metrics
from run_viqblend import ALPHAS
from viqblend import component_forecasts

ARCHIVE = ROOT / "data"
SOURCES = ARCHIVE / "sources"
PARTS = ("qr", "gjr", "tail", "adaptive")
HISTORICAL = {0.05: np.array([.40, .15, .15, .30]), 0.01: np.array([.10, .225, .225, .45])}
UNIFORM = np.full(4, .25)


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify_manifest(path, root, byte_key="bytes"):
    entries = read_json(path)
    for entry in entries:
        payload = (root / entry["file"]).read_bytes()
        if (hashlib.sha256(payload).hexdigest() != entry["sha256"]
                or (byte_key in entry and entry[byte_key] != len(payload))):
            raise ValueError(f"Source hash or size mismatch: {entry['file']}")
    return entries


def series(frame, date, value, name, fmt, start="2010-01-01"):
    return normalise(frame, date, value, name, fmt, start)[0].dropna().set_index("Date")[name]


def india_sources():
    nifty = pd.DataFrame(read_json(ARCHIVE / "raw/nifty50.json"))
    volatility = pd.DataFrame(read_json(ARCHIVE / "raw/india_vix.json"))
    close = series(nifty, "HistoricalDate", "CLOSE", "Close", "%d %b %Y")
    vix = series(volatility, "HistoricalDate", "CLOSE", "VIX", "%d %b %Y")
    recovered = []
    for entry in verify_manifest(ARCHIVE / "reports/nse_gap_sources.json", ROOT):
        date = pd.Timestamp(entry["Date"])
        report = pd.read_csv(ROOT / entry["file"])
        row = report.loc[report["Index Name"].str.strip().str.casefold().eq("india vix")]
        if len(row) != 1 or float(row["Closing Index Value"].iloc[0]) != entry["VIX"]:
            raise ValueError(f"Daily NSE recovery mismatch on {date.date()}")
        recovered.append((date, entry["VIX"]))
    recovered.extend((pd.Timestamp(entry["Date"]), entry["VIX"]) for entry in checked_recovery())
    extra = pd.Series(dict(recovered), name="VIX")
    # The recovered values should complement the index joins without replacing existing observations.
    if not extra.index.is_unique or not vix.index.intersection(extra.index).empty:
        raise ValueError("Overlapping India VIX source records")
    return close, pd.concat([vix, extra]).sort_index().rename_axis("Date")


def us_sources(aligned):
    fred = read_csv(ARCHIVE / "raw/sp500.csv")
    cboe = read_csv(SOURCES / "cboe_spx.csv")
    f = series(fred, "observation_date", "SP500", "Close", "%Y-%m-%d")
    c = series(cboe, "DATE", "SPX", "Close", "%m/%d/%Y")
    if not f.index.equals(c.loc[f.index.min():].index):
        raise ValueError("Cboe and archived FRED have different overlap calendars")
    vix = series(read_csv(ARCHIVE / "raw/cboe_vix.csv"), "DATE", "CLOSE", "VIX", "%m/%d/%Y")
    close = pd.concat([c.loc[c.index < f.index.min()], f]) if aligned else f.loc["2017":]
    return close, vix


def nasdaq_sources():
    verify_manifest(SOURCES / "nasdaq_manifest.json", SOURCES)
    n = read_csv(SOURCES / "nasdaq100.csv")
    v = read_csv(SOURCES / "vxn.csv")
    close = series(n, "observation_date", "NASDAQ100", "Close", "%Y-%m-%d").loc[:"2025-12-31"]
    vix = series(v, "DATE", "CLOSE", "VIX", "%m/%d/%Y").loc[:"2025-12-31"]
    # A near-duplicate FRED row on Good Friday 2019 is not an equity close.
    holiday = pd.Timestamp("2019-04-19")
    if holiday in close.index:
        if holiday in vix.index or abs(close[holiday] - close["2019-04-18"]) > .01:
            raise ValueError("Expected the documented non-session row on Good Friday 2019")
        close = close.drop(holiday)
    return close, vix


def build_sessions(close, vix, split_ends):
    frame = close.to_frame().join(vix).reset_index()
    frame["Return"] = 100 * np.log(frame.Close / frame.Close.shift(1))
    frame["Loss"] = -frame.Return
    for window in (5, 21, 63):
        frame[f"RV_{window}"] = frame.Return.shift(1).rolling(window).std(ddof=1)
    rank = frame.VIX.rolling(252).apply(lambda x: np.mean(x <= x[-1]), raw=True)
    frame["VIX_Percentile"] = rank
    frame["VIX_Change"] = frame.VIX.diff()
    frame["Market_Regime"] = np.select([rank.lt(.30), rank.between(.30, .80), rank.gt(.80)],
                                      ["Calm", "Normal", "Highly uncertain"], default="")
    frame["VIX_Lag1"] = frame.VIX.shift(1)
    frame["VIX_Percentile_Lag1"] = rank.shift(1)
    frame["Forecast_Origin_Date"] = frame.Date.shift(1)
    frame["Forecast_Origin_Regime"] = frame.Market_Regime.shift(1)
    train_end, validation_end = split_ends
    frame["Split"] = np.select([frame.Date.le(train_end), frame.Date.le(validation_end)],
                               ["Train", "Validation"], default="Test")
    frame["Common_Test_Period"] = frame.Date.ge("2021-01-01") & frame.Split.eq("Test")
    return frame


def audit_dates(destination):
    verify_manifest(ARCHIVE / "reports/source_manifest.json", ROOT)
    verify_manifest(SOURCES / "manifest.json", SOURCES)
    close, vix = india_sources()
    # Both the daily index reports and the later bulk fetch corroborate sampled NSE closes.
    for date in ("2026-11-08", "2026-11-27"):
        report = read_csv(SOURCES / f"nse_{date}.csv").set_index("Index Name")
        np.testing.assert_allclose(report.loc[["Nifty 50", "India VIX"], "Closing Index Value"],
                                   [close.at[date], vix.at[date]], rtol=0, atol=1e-8)
    fresh_india = series(pd.DataFrame(read_json(SOURCES / "nse_nov_2026_nifty50.json")),
                         "HistoricalDate", "CLOSE", "Close", "%d %b %Y")
    pd.testing.assert_series_equal(close.loc["2026-11"], fresh_india, check_freq=False)
    frozen = series(read_csv(ARCHIVE / "raw/sp500.csv"),
                    "observation_date", "SP500", "Close", "%Y-%m-%d")
    fred = series(read_csv(SOURCES / "fred_current.csv"),
                  "observation_date", "SP500", "Close", "%Y-%m-%d")
    overlap = frozen.index.intersection(fred.index)
    if len(overlap) < 2400:
        raise ValueError("Unexpectedly short FRED source audit intersection")
    pd.testing.assert_series_equal(frozen.loc[overlap], fred.loc[overlap], check_freq=False)
    cboe = series(read_csv(SOURCES / "cboe_spx.csv"), "DATE", "SPX", "Close", "%m/%d/%Y")
    pd.testing.assert_index_equal(frozen.index, cboe.loc[frozen.index.min():].index)
    disagreement = frozen.sub(cboe.loc[frozen.index]).abs().gt(.005)
    us_discrepancies = pd.concat([frozen.rename("Frozen_FRED"), cboe.rename("Cboe")], axis=1)
    us_discrepancies.loc[disagreement[disagreement].index].to_csv(destination / "us_price_discrepancies.csv")
    gaps = close.index.difference(vix.index)
    if len(gaps) != 135 or gaps[-1] != pd.Timestamp("2010-07-16"):
        raise ValueError("Unexpected remaining India VIX gaps")
    return {
        "fresh_fred_confirmed_closes": len(overlap),
        "cboe_fred_overlap_sessions": len(frozen),
        "cboe_fred_differing_closes_above_half_cent": int(disagreement.sum()),
        "nse_november_bulk_confirmed_closes": len(fresh_india),
        "nse_independent_daily_spot_checks": ["2026-11-08", "2026-11-27"],
        "india_missing_vix_count": len(gaps),
        "india_missing_vix_first": str(gaps[0].date()),
        "india_missing_vix_last": str(gaps[-1].date()),
    }


def fit_components(frame):
    audits = {}
    for tag, asymmetric in (("garch", False), ("gjr", True)):
        path, audits[tag] = garch_forecasts(frame, asymmetric=asymmetric)
        frame = pd.concat([frame, path.add_prefix(f"{tag}_")], axis=1)
    frame["RV_Percentile"] = frame.RV_21.rolling(252).apply(lambda x: np.mean(x <= x[-1]), raw=True)
    valid = frame[["Loss", "garch_sigma", "VIX_Percentile_Lag1", "RV_Percentile"]].notna().all(axis=1)
    train = frame.Split.eq("Train")
    last_gap = np.flatnonzero(train & ~valid)[-1]
    if not valid.iloc[last_gap + 1:].all():
        raise ValueError("A validation or test session lacks a required feature")
    frame["eligible"] = frame.index > last_gap
    idx = np.flatnonzero(frame.eligible)
    warm = frame.eligible & train
    if warm.sum() < 100:
        raise ValueError("Fewer than 100 eligible warm-up sessions")
    centre = float(frame.loc[warm, "VIX_Percentile_Lag1"].mean())
    s0 = float(frame.loc[warm, "garch_sigma"].mean())
    for alpha in ALPHAS:
        predictions, audit = quantile_regression_forecasts(frame, alpha)
        audits[f"qr_{alpha}"] = audit
        eligible = frame.iloc[idx].copy()
        eligible[f"qr_{alpha}"] = predictions[idx]
        eligible["sigma"] = eligible.garch_sigma
        eligible[f"base_var_{alpha}"] = eligible[f"garch_base_var_{alpha}"]
        parts = component_forecasts(frame, eligible, idx, alpha, centre=centre, s0=s0,
                                     rate=2, share=.01)
        frame[f"raw_qr_{alpha}"] = predictions
        for name, path in zip(PARTS, parts.T, strict=True):
            frame.loc[idx, f"{name}_{alpha}"] = path
    return frame, audits, {"warm_n": int(warm.sum()), "start": str(frame.loc[warm, "Date"].min().date()),
                           "centre": centre, "s0": s0}


def fit_weights(q, loss, alpha, row_weights):
    """Solve quantile regression with a convex combination and no intercept."""
    n, k = q.shape
    objective = np.r_[np.zeros(k), (1 - alpha) * row_weights, alpha * row_weights]
    design = hstack([csr_matrix(q), eye(n), -eye(n)])
    scale_row = csr_matrix(np.r_[np.ones(k), np.zeros(2 * n)][None, :])
    fit = linprog(objective, A_eq=vstack([design, scale_row]), b_eq=np.r_[loss, 1.],
                  bounds=(0, None), method="highs")
    if not fit.success:
        raise RuntimeError(f"Simplex pinball fit failed: {fit.message}")
    return fit.x[:k]


def score_frames(frames, destination, protocol, external_weights=None):
    pooled_freeze = max(frame.loc[frame.Split.eq("Validation"), "Date"].max()
                        for frame in frames.values())
    estimates = {}
    for alpha in ALPHAS:
        val = {name: frame.loc[frame.Split.eq("Validation")] for name, frame in frames.items()}
        q = {name: rows[[f"{part}_{alpha}" for part in PARTS]].to_numpy() for name, rows in val.items()}
        y = {name: rows.Loss.to_numpy() for name, rows in val.items()}
        market_weights = ({name: fit_weights(q[name], y[name], alpha, np.ones(len(y[name])) / len(y[name]))
                           for name in q} if external_weights is None else {})
        if external_weights is None:
            pooled = fit_weights(np.concatenate(list(q.values())), np.concatenate(list(y.values())),
                                 alpha, np.concatenate([np.full(len(a), 1 / (len(y) * len(a))) for a in y.values()]))
        else:
            pooled = np.asarray(external_weights[str(alpha)]["pooled"], dtype=float)
        estimates[str(alpha)] = {"pooled": pooled.tolist(),
                                  "market": {name: weights.tolist() for name, weights in market_weights.items()}}
    write_json(destination / "weights.json", estimates)

    metrics, daily = [], []
    for market, frame in frames.items():
        test = frame.loc[frame.Split.eq("Test")].copy()
        matrices = {alpha: test[[f"{part}_{alpha}" for part in PARTS]].to_numpy() for alpha in ALPHAS}
        rules = {
            "ViQBlend-equal": {a: UNIFORM for a in ALPHAS},
            "ViQBlend-validation-pooled": {a: estimates[str(a)]["pooled"] for a in ALPHAS},
        }
        if external_weights is None:
            rules.update({
                "ViQBlend-historical-weights": HISTORICAL,
                "ViQBlend-validation-market": {a: estimates[str(a)]["market"][market] for a in ALPHAS},
            })
        paths = {}
        crossings = {}
        for name, weights in rules.items():
            issued = np.column_stack([matrices[a] @ weights[a] for a in ALPHAS])
            if protocol == "original" and name == "ViQBlend-validation-pooled":
                prefreeze = test.Date.le(pooled_freeze).to_numpy()
                local_weights = [estimates[str(a)]["market"][market] for a in ALPHAS]
                issued[prefreeze] = np.column_stack([matrices[a][prefreeze] @ w
                                                     for a, w in zip(ALPHAS, local_weights, strict=True)])
            paths[name] = np.sort(issued, axis=1)
            crossings[name] = int((issued[:, 0] > issued[:, 1]).sum())
        for col, part in enumerate(PARTS):
            paths[part] = np.column_stack([matrices[a][:, col] for a in ALPHAS])
        paths["garch"] = test[[f"garch_base_var_{a}" for a in ALPHAS]].to_numpy()
        for key, path in paths.items():
            for col, alpha in enumerate(ALPHAS):
                q = path[:, col]
                common = {"market": market, "alpha": alpha, "model_id": key}
                metrics.append({**common, **coverage_metrics(test.Loss, q, alpha),
                                "pre_sort_crossings": crossings.get(key, "")})
                daily.append(pd.DataFrame({**common, "date": test.Date, "loss": test.Loss, "predicted_var": q}))
    pd.DataFrame(metrics).to_csv(destination / "main_metrics.csv", index=False)
    pd.concat(daily, ignore_index=True).to_csv(destination / "daily_forecasts.csv.gz", index=False,
                                               date_format="%Y-%m-%d",
                                               compression={"method": "gzip", "mtime": 0})


def materialize(protocol, destination, external_weights):
    destination.mkdir(parents=True, exist_ok=False)
    if protocol != "nasdaq":
        write_json(destination / "source_audit.json", audit_dates(destination))
    common = ("2017-12-31", "2019-12-31")
    if protocol == "nasdaq":
        weights = read_json(external_weights)
        jobs = {"Nasdaq100": (*nasdaq_sources(), common)}
    else:
        weights = None
        aligned = protocol == "aligned"
        jobs = {"India": (*india_sources(), common),
                "US": (*us_sources(aligned), common if aligned else ("2020-06-30", "2020-12-31"))}

    data_dir = destination / "processed"
    data_dir.mkdir()
    counts, frames, warmups = [], {}, {}
    for market, (close, vix, splits) in jobs.items():
        data = build_sessions(close, vix, splits)
        file = data_dir / f"{market}_Final.csv"
        data.to_csv(file, index=False, date_format="%Y-%m-%d", float_format="%.12g")
        data = read_csv(file, parse_dates=["Date"])
        if protocol == "original":
            frozen = read_csv(ARCHIVE / f"expanded/processed/{market}_Final.csv", parse_dates=["Date"])
            for key in ("Date", "Split"):
                pd.testing.assert_series_equal(data[key], frozen[key])
            keys = ["Close", "VIX", "Loss", "RV_21", "VIX_Percentile_Lag1"]
            np.testing.assert_allclose(data[keys], frozen[keys], rtol=0, atol=1e-12)
        for name, chunk in data.groupby("Split", sort=False):
            chunk.to_csv(data_dir / f"{market}_{name}.csv", index=False, date_format="%Y-%m-%d", float_format="%.12g")
            counts.append({"market": market, "split": name, "first": str(chunk.Date.min().date()),
                           "last": str(chunk.Date.max().date()), "closes": len(chunk),
                           "returns": int(chunk.Loss.count()), "missing_vix": int(chunk.VIX.isna().sum())})
        print(f"{market}: fitting the two GARCH models and both regressions", flush=True)
        frame, audits, warmups[market] = fit_components(data)
        frames[market] = frame
        frame.to_csv(destination / f"{market}_components.csv.gz", index=False, date_format="%Y-%m-%d",
                     compression={"method": "gzip", "mtime": 0})
        for model, audit in audits.items():
            write_json(destination / f"{market}_{model}_audit.json", audit)

    pd.DataFrame(counts).to_csv(destination / "split_counts.csv", index=False)
    write_json(destination / "warmups.json", warmups)
    score_frames(frames, destination, protocol, weights)
    print(pd.DataFrame(counts).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=("original", "aligned", "nasdaq"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--external-weights", type=Path, help="Frozen aligned-market weights.json")
    args = parser.parse_args()
    if args.protocol == "nasdaq" and args.external_weights is None:
        parser.error("--external-weights is required for nasdaq")
    materialize(args.protocol, args.output, args.external_weights)
