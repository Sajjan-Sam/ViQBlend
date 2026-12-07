"""Verify the official India VIX backfill and build the expanded data snapshot."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from prepare_data import ROOT, main as prepare

BACKFILL = ROOT / "data/backfill"


def checked_recovery():
    closes = {}
    manifest = json.loads((BACKFILL / "raw_source_manifest.json").read_text())
    files = {entry["file"]: entry for entry in manifest}
    for file, entry in files.items():
        payload = (ROOT / file).read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry["sha256"] or len(payload) != entry["bytes"]:
            raise ValueError(f"Backfill raw source changed: {file}")
        rows = json.loads(payload)["data"]
        if len(rows) != entry["rows"]:
            raise ValueError(f"Unexpected number of records in {file}")
        for row in rows:
            date = pd.to_datetime(row["EOD_TIMESTAMP"], format="%d-%b-%Y").date().isoformat()
            if date in closes or row["EOD_INDEX_NAME"].casefold() != "india vix":
                raise ValueError(f"Unexpected India VIX source record for {date}")
            closes[date] = (row["EOD_CLOSE_INDEX_VAL"], file)

    frozen = pd.read_csv(ROOT / "data/processed/India_Final.csv")
    gaps = set(frozen.loc[frozen.VIX.isna(), "Date"])
    records = json.loads((BACKFILL / "recovered_close_records.json").read_text())
    dates = [row["Date"] for row in records]
    if set(dates) != gaps.intersection(closes) or len(set(dates)) != len(dates):
        raise ValueError("Backfill record list does not match frozen gaps")
    for row in records:
        if (closes[row["Date"]] != (row["VIX"], row["file"])
                or files[row["file"]]["sha256"] != row["sha256"]
                or row["VIX"] <= 0):
            raise ValueError(f"Backfill close mismatch for {row['Date']}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New data directory")
    args = parser.parse_args()
    recovery = checked_recovery()
    args.output.mkdir(parents=True, exist_ok=False)
    prepare(additional_vix=recovery, output_root=args.output)
    print(f"Verified and added {len(recovery)} official India VIX closes")
