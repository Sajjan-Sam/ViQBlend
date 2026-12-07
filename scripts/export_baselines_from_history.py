"""Re-export the baseline-only panel from the historical VaR archives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_metrics import coverage_metrics
from run_vtag_e_research import ROOT, evaluate
from verify_vtag_e_research import ARCHIVES, combined_archive, read


FAMILIES = {
    "B1": "SPCI",
    "B2": "SAOCP",
    "B3": "Conformal PID",
    "B4": "DtACI",
    "B5": "ECI",
    "B6": "CPTC",
    "B7": "Online conformal quantile tracking",
    "B8": "COP",
    "R1": "Symmetric Student-t GARCH",
    "R2": "Scalar calibration on symmetric Student-t GARCH",
    "R3": "Realized-volatility pulse calibration",
    "R4": "Direct lagged-VIX and realized-volatility quantile regression",
    "TWC": "Trailing empirical score quantile",
    "RWC": "Recency-weighted empirical score quantile",
}
GJR = {
    "robustness/GJR_base/GJR_GARCH_t_base": "Asymmetric Student-t GJR-GARCH",
    "robustness/R2/GJR_GARCH_t": "Scalar calibration on asymmetric Student-t GJR-GARCH",
}
BASELINE_IDS = {
    f"{source}/{family}"
    for source in ("main", "original", "retuned", "safety_rerun")
    for family in FAMILIES
} | GJR.keys()
FINAL_PATH = "results/vtag_e_final_20261202/daily_forecasts.csv"
SETTINGS_DIRS = {
    "original": "results",
    "retuned": "results/retuned_20261201_final",
    "safety_rerun": "results/audit_round2/safety_rerun",
}
KEYS = ["market", "alpha", "date"]


def archived_settings(market, alpha, archive_id):
    source, family, *_ = archive_id.split("/")
    if source == "robustness":
        relative = "results/robustness_settings.json"
        entry = json.loads((ROOT / relative).read_text())[f"{market}_{alpha}_GJR_GARCH_t"]
        params = {"asymmetric": True, "distribution": "Student-t", "refit": entry["metadata"]["refit"]}
        if family == "R2":
            params.update(entry["R2"])
    else:
        if source == "main":
            prefix = {"India": "16", "US": "19"}[market]
            relative = f"results/vtag_c_20261201/inputs/{prefix}_{market}_settings.json"
        else:
            relative = f"{SETTINGS_DIRS[source]}/{market}_settings.json"
        params = json.loads((ROOT / relative).read_text())["selected"][str(alpha)][family]
        if family == "R1":
            params = {"asymmetric": False, "distribution": "Student-t", "refit": 21}
    return relative, json.dumps(params, sort_keys=True, separators=(",", ":"))


def count_distinct(forecasts):
    representatives = []
    for current in forecasts.to_numpy().T:
        if not any(np.allclose(current, other, rtol=0, atol=1e-10) for other in representatives):
            representatives.append(current)
    return len(representatives)


def export(output):
    output.mkdir(parents=True, exist_ok=True)
    if any(path.name != Path(__file__).name for path in output.iterdir()):
        raise ValueError("Use a new output directory")
    baseline = combined_archive().loc[lambda frame: frame.model_id.isin(BASELINE_IDS)].copy()
    if set(baseline.model_id) != BASELINE_IDS:
        raise ValueError("Missing baseline archive entries")
    final = read(ROOT / FINAL_PATH)
    final = final.loc[final.split.eq("Test"), KEYS + ["model_id", "split", "loss", "predicted_var"]]
    if len(final) != 6398 or final.duplicated(KEYS).any():
        raise ValueError("Unexpected saved final forecast panel")
    final_metrics, all_pairs = evaluate(final, baseline, output, 2000, stem="baseline_only_",
                                       benchmark_size=len(BASELINE_IDS))
    metrics, settings = [], []
    for (market, alpha, model_id), group in baseline.groupby(["market", "alpha", "model_id"]):
        values = coverage_metrics(group.loss, group.predicted_var, alpha)
        metrics.append({"market": market, "alpha": alpha, "model_id": model_id, **values})
        source, choice = archived_settings(market, alpha, model_id)
        settings.append({"market": market, "alpha": alpha, "model_id": model_id, "settings_path": source,
                         "settings_json": choice})
    baseline_metrics = pd.DataFrame(metrics)
    baseline_metrics.to_csv(output / "baseline_coverage_metrics.csv", index=False, float_format="%.17g")
    pd.DataFrame(settings).to_csv(output / "baseline_settings.csv", index=False)

    wide = baseline.pivot(index=KEYS, columns="model_id", values="predicted_var").reset_index()
    wide.columns.name = None
    wide = final[KEYS + ["loss", "predicted_var"]].rename(
        columns={"predicted_var": "VTAG_E_final"}).merge(wide, on=KEYS, validate="one_to_one").sort_values(KEYS)
    if not np.isfinite(wide.drop(columns=KEYS).to_numpy()).all():
        raise ValueError("Incomplete matched baseline paths")
    daily_path = output / "baseline_daily_paths.csv.gz"
    wide.to_csv(daily_path, index=False, float_format="%.17g",
                compression={"method": "gzip", "compresslevel": 9, "mtime": 0})
    restored = read(daily_path)
    pd.testing.assert_frame_equal(restored, wide.reset_index(drop=True), check_exact=True)

    coverage = baseline_metrics[["market", "alpha", "model_id", "violations", "violation_rate_pct"]].rename(
        columns={"model_id": "archive_leader", "violations": "leader_violations",
                 "violation_rate_pct": "leader_violation_rate_pct"})
    leaders = final_metrics[["market", "alpha", "N", "model_id", "quantile_loss", "violations",
                             "violation_rate_pct", "archive_leader", "archive_leader_loss",
                             "relative_delta_pct", "comparators", "rank", "strict_win_all"]].merge(
        coverage, on=["market", "alpha", "archive_leader"], validate="one_to_one")
    distinct = [{"market": market, "alpha": alpha, "distinct_paths": count_distinct(group[sorted(BASELINE_IDS)])}
                for (market, alpha), group in wide.groupby(["market", "alpha"])]
    leaders = leaders.merge(pd.DataFrame(distinct), on=["market", "alpha"], validate="one_to_one")
    leaders.to_csv(output / "baseline_leaders.csv", index=False, float_format="%.17g")
    leader_pairs = all_pairs.merge(leaders[["market", "alpha", "archive_leader"]],
                                   left_on=["market", "alpha", "comparator"],
                                   right_on=["market", "alpha", "archive_leader"]).drop(columns="archive_leader")
    leader_pairs.to_csv(output / "baseline_leader_intervals.csv", index=False, float_format="%.17g")

    catalog = [{"model_id": model_id, "method": GJR.get(model_id) or FAMILIES[model_id.split("/")[1]],
                "forecast_path": ARCHIVES[model_id.split("/")[0]]}
               for model_id in sorted(BASELINE_IDS)]
    provenance = {relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
                  for relative in [*ARCHIVES.values(), FINAL_PATH,
                                   *sorted({row["settings_path"] for row in settings})]}
    (output / "provenance.json").write_text(json.dumps({"entries": catalog, "input_sha256": provenance}, indent=2) + "\n")

    print(leaders.to_string(index=False))
    print(leader_pairs[["market", "alpha", "comparator", "block_length", "difference", "ci_low", "ci_high"]].to_string(index=False))
    print(f"{len(BASELINE_IDS)} baseline entries, {len(baseline)} matched archived forecasts, "
          f"{len(baseline_metrics)} coverage rows, {len(all_pairs)} paired intervals, {len(leader_pairs)} leader intervals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
