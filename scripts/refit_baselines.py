"""Fresh fits and validation searches for the original sixteen comparators."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causal_forecasts import garch_forecasts
from experiment_metrics import coverage_metrics, pinball
from run_viqblend import ALPHAS
from score_backfilled_baselines import STANDARD, scalar_adjustment

WORKER = """
import sys
import run_experiments as e
e.ALPHAS = (float(sys.argv[2]),)
e.run_market(sys.argv[1])
"""
LEGACY = Path(__file__).with_name("baseline_engine")
KEYS = ["market", "alpha", "date"]


def run_grid(processed, work, market, alpha):
    work.mkdir()
    output = work / "results"
    output.mkdir()
    (work / "data").mkdir()
    (work / "data/processed").symlink_to(processed, target_is_directory=True)
    (work / "external").symlink_to(ROOT / "external", target_is_directory=True)
    for file in ["causal_forecasts.py", "baseline_adapters.py", "experiment_metrics.py", "requirements.txt"]:
        shutil.copyfile(ROOT / file, work / file)
    for file in ["run_experiments.py", "M1_VTAG_calibration.py"]:
        shutil.copyfile(LEGACY / file, work / file)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "LOKY_MAX_CPU_COUNT": "2", "PYTHONNOUSERSITE": "1"}
    log = work / "run.log"
    with log.open("w") as stdout:
        subprocess.run([sys.executable, "-c", WORKER, market, str(alpha)], cwd=work,
                       env=env, stdout=stdout, stderr=subprocess.STDOUT, check=True)
    return output


def build_panel(processed, paths, output):
    frames, settings, grids, metrics = [], {}, [], []
    for market in sorted({market for market, _ in paths}):
        raw = pd.read_csv(processed / f"{market}_Final.csv", float_precision="round_trip", parse_dates=["Date"])
        asymmetric, gjr_audit = garch_forecasts(raw, asymmetric=True)
        (output / f"{market}_gjr_audit.json").write_text(json.dumps(gjr_audit, indent=2) + "\n")
        settings[market] = {}
        for alpha in ALPHAS:
            source = paths[market, alpha]
            assert not json.loads((source / f"{market}_failures.json").read_text())
            daily = pd.read_csv(source / f"{market}_daily_forecasts.csv", float_precision="round_trip")
            daily = daily.loc[daily.model_id.isin(STANDARD)]
            index = daily.loc[daily.model_id.eq("R1"), ["date", "loss", "split"]].set_index("date")
            col = f"base_var_{alpha}"
            gjr = asymmetric.assign(date=raw.Date.dt.strftime("%Y-%m-%d")).set_index("date").loc[index.index]
            loss = index.loss.to_numpy()
            g = gjr[col].to_numpy()
            validation = index.split.eq("Validation")
            trials = []
            for rate in (.025, .05, .1, .2):
                prediction = scalar_adjustment(g, gjr.sigma.to_numpy(), loss, alpha, rate)
                score = pinball(loss[validation], prediction[validation], alpha).mean()
                trials.append((score, rate, prediction))
            _, rate, q = min(trials, key=lambda row: row[0])

            test = index.split.eq("Test")
            wide = daily.pivot(index="date", columns="model_id", values="predicted_var").reindex(index.index)
            if set(wide) != set(STANDARD) or not np.isfinite(wide.loc[test]).all().all():
                raise ValueError(f"Incomplete original comparator panel for {market}, {alpha}")
            wide["GJR"], wide["GJR_R2"] = g, q
            wide = wide.loc[test].copy().reset_index()
            wide["loss"], wide["market"], wide["alpha"] = loss[test], market, alpha
            frames.append(wide)
            for model in [*STANDARD, "GJR", "GJR_R2"]:
                metrics.append({"market": market, "alpha": alpha, "model_id": model,
                                **coverage_metrics(wide.loss, wide[model], alpha)})
            choices = json.loads((source / f"{market}_settings.json").read_text())["selected"][str(alpha)]
            settings[market][str(alpha)] = {model: choices[model] for model in STANDARD}
            settings[market][str(alpha)].update({
                "GJR": {"refit": 21, "distribution": "Student-t"},
                "GJR_R2": {"eta": rate, "gamma": 0.0},
            })
            grid = pd.read_csv(source / f"{market}_validation_grid.csv")
            if "error" in grid and grid.loc[grid.model_id.isin(STANDARD), "error"].notna().any():
                raise ValueError(f"Failed validation candidates for {market}, {alpha}")
            grids.append(grid.loc[grid.model_id.isin(STANDARD)])
            grids.append(pd.DataFrame([{"market": market, "alpha": alpha, "model_id": "GJR_R2",
                                        "parameters": json.dumps({"eta": r, "gamma": 0.}),
                                        "validation_QL": loss_score, "frozen_from_India": False}
                                       for loss_score, r, _ in trials]))
    panel = pd.concat(frames, ignore_index=True)
    panel.to_csv(output / "baseline_panel.csv.gz", index=False, float_format="%.17g",
                 compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(metrics).to_csv(output / "baseline_metrics.csv", index=False)
    pd.concat(grids, ignore_index=True).to_csv(output / "baseline_validation_grid.csv", index=False)
    (output / "baseline_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    return panel


def compare_archived(panel, output):
    reference = pd.read_csv(ROOT / "results/baselines/backfilled/daily_paths.csv.gz", float_precision="round_trip")
    rows = []
    for (market, alpha), fresh in panel.groupby(["market", "alpha"]):
        old = reference.loc[reference.market.eq(market) & reference.alpha.eq(alpha)]
        fresh = fresh.set_index("date").sort_index()
        old = old.set_index("date").sort_index()
        pd.testing.assert_index_equal(fresh.index, old.index)
        np.testing.assert_allclose(fresh.loss, old.loss, atol=1e-12, rtol=0)
        for name in [*STANDARD, "GJR", "GJR_R2"]:
            difference = (fresh[name] - old[name]).abs()
            rows.append({"market": market, "alpha": alpha, "model_id": name, "sessions": len(difference),
                         "maximum_absolute_difference": difference.max(),
                         "different_at_1e-10": int(difference.gt(1e-10).sum()),
                         "fresh_pinball": pinball(fresh.loss, fresh[name], alpha).mean(),
                         "archived_pinball": pinball(old.loss, old[name], alpha).mean()})
    pd.DataFrame(rows).to_csv(output / "baseline_archive_verification.csv", index=False)


def refit(processed, output, markets, verify_archive):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="viqblend-baseline-") as temp:
        work = Path(temp)
        jobs = [(market, alpha) for market in markets for alpha in ALPHAS]
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = {job: pool.submit(run_grid, processed, work / f"{job[0]}-{job[1]}", *job) for job in jobs}
            paths = {}
            for job, task in tasks.items():
                try:
                    paths[job] = task.result()
                finally:
                    log = work / f"{job[0]}-{job[1]}" / "run.log"
                    if log.exists():
                        shutil.copyfile(log, output / f"{job[0]}_{job[1]}_baseline.log")
        panel = build_panel(processed, paths, output)
    if verify_archive:
        compare_archived(panel, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--markets", nargs="+", default=["India", "US"])
    parser.add_argument("--verify-archive", action="store_true")
    args = parser.parse_args()
    refit(args.processed.resolve(), args.output.resolve(), args.markets, args.verify_archive)
