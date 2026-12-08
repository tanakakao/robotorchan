"""Hourly household electricity forecasting using UCI dataset 235 (CC BY 4.0)."""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import torch
from air_quality import METHODS, run


def load_archive(path):
    """Aggregate minute readings into complete hourly means without imputation."""
    totals = defaultdict(float)
    counts = defaultdict(int)
    with ZipFile(path) as archive:
        with archive.open("household_power_consumption.txt") as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"), delimiter=";")
            first = None
            last = None
            for row in reader:
                stamp = datetime.strptime(row["Date"] + " " + row["Time"], "%d/%m/%Y %H:%M:%S")
                if first is None:
                    first = stamp.replace(minute=0, second=0)
                if last is not None and stamp <= last:
                    raise ValueError("Non-increasing minute timestamps")
                last = stamp
                hour = int((stamp - first).total_seconds() // 3600)
                value = row["Global_active_power"]
                if value not in ("?", ""):
                    totals[hour] += float(value)
                    counts[hour] += 1
    if first is None or last is None:
        raise ValueError("Empty power archive")
    n = int((last - first).total_seconds() // 3600) + 1
    y = torch.full((n,), torch.nan, dtype=torch.double)
    for hour, count in counts.items():
        if count == 60:
            y[hour] = totals[hour] / count
    return first.isoformat(), y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first, values = load_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    starts = (24 * 30, 24 * 180, 24 * 365)
    manifest = {
        "source": (
            "https://archive.ics.uci.edu/dataset/235/"
            "individual+household+electric+power+consumption"
        ),
        "license": "CC BY 4.0",
        "sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "first_timestamp": first,
        "column": "Global_active_power",
        "unit": "kW",
        "aggregation": "mean of 60 observed minute readings; otherwise missing",
        "starts": starts,
        "methods": METHODS,
        "initial_hours": 168,
        "window_hours": 216,
        "stride_hours": 6,
        "horizons": 6,
        "fit_steps": 5,
    }
    (args.output / "power_manifest.json").write_text(json.dumps(manifest, indent=2))
    with (args.output / "power.jsonl").open("w") as stream:
        for start in starts:
            if len(values) < start + 216 or not torch.isfinite(values[start : start + 168]).any():
                raise ValueError("Insufficient chronological history")
            for method in METHODS:
                row = run(values, start, method)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()


if __name__ == "__main__":
    main()
