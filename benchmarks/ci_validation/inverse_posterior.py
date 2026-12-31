"""Check completeness and internal consistency of the paired inverse pilot."""

import json
import math
import statistics
import sys
from pathlib import Path


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite benchmark value.")
    return number


def load(text):
    return json.loads(text, parse_constant=finite, parse_float=finite)


root = Path(sys.argv[1])
summary = load((root / "summary.json").read_text())
info = load((root / "provenance.json").read_text())
assert len(info["revision"]) == 40 and info["packages"]["torch"] and info["packages"]["botorch"]
assert info["device"] == "cpu" and info["dtype"] == "float64"
assert info["seconds"] > 0 and info["peak_rss_bytes"] > 0
assert summary["mode"] in ("smoke", "research")
research = summary["mode"] == "research"
seeds = range(1000, 1020) if research else range(3)
metrics = ["mean_error", "covariance_error", "mmd_squared", "log_predictive"]
assert summary["metrics"] == metrics and summary["draws"] == 2048
assert all(
    math.isclose(x, y) for x, y in zip(summary["reference"]["mean"], [7 / 13, 10 / 13], strict=True)
)
rows = [load(line) for line in (root / "raw.jsonl").read_text().splitlines()]
radii = {"full": 0.4, "wide": 1.2, "mean": 0.4}
assert set(summary["methods"]) == radii.keys()
assert len(rows) == len(seeds) * len(radii)
for name, radius in radii.items():
    group = [r for r in rows if r["method"] == name]
    assert sorted(r["seed"] for r in group) == list(seeds)
    for row in group:
        assert row["radius"] == radius and row["bandwidth"] > 0
        assert 2048 <= row["accepted"] <= row["evaluations"] == 524288, row
        assert row["rate"] == row["accepted"] / row["evaluations"]
        assert row["simulation_seconds"] >= 0 and row["inference_seconds"] >= 0
        assert set(row["metrics"]) == set(metrics)
    method = summary["methods"][name]
    assert method["completed"] == len(seeds)
    assert len(method["mc_se"]) == len(metrics)
    for key, reported in zip(metrics, method["mean"], strict=True):
        assert math.isclose(
            statistics.mean(r["metrics"][key] for r in group), reported, abs_tol=1e-12
        )
    if name != "full":
        assert method["paired"] == list(seeds)
        delta = method["minus_full"]
        assert all(lo <= hi for lo, hi in zip(delta["lower"], delta["upper"], strict=True))
        for a, b, d in zip(
            method["mean"], summary["methods"]["full"]["mean"], delta["mean"], strict=True
        ):
            assert math.isclose(a - b, d, abs_tol=1e-12)

ranks = [load(line) for line in (root / "ranks.jsonl").read_text().splitlines()]
assert [r["seed"] for r in ranks] == list(range(3000, 3200 if research else 3003))
counts = [0] * 10
covered = 0
missing = []
for row in ranks:
    assert 0 <= row["accepted"] <= row["evaluations"] == 65536
    if row["accepted"] < 99:
        assert row["rank"] is None
        missing.append(row["seed"])
    else:
        rank = row["rank"]
        assert 0 <= rank < 100
        counts[rank // 10] += 1
        covered += 5 <= rank < 95
coverage = summary["coverage"]
assert coverage["shortfalls"] == missing and coverage["histogram"] == counts
assert coverage["covered"] == covered and coverage["completed"] == sum(counts) > 0
smc = summary["smc"]
assert math.isclose(smc["mass"], 1.0) and smc["temperatures"][-1] == 1.0
assert len(smc["temperatures"]) == len(smc["ess"]) == len(smc["resampled"])
assert all(0 < v <= 512 + 1e-8 for v in smc["ess"])
assert sum(smc["resampled"]) == len(smc["acceptance"])
assert (root / "posterior.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
print(f"Validated {len(rows)} ABC runs and {len(ranks)} rank trials ({len(missing)} shortfalls).")
