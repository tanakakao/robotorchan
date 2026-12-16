import csv
import json
import math
from pathlib import Path

root = Path("temporal-output")
manifest = json.loads((root / "beijing_spatial_manifest.json").read_text())
rows = [json.loads(line) for line in (root / "beijing_spatial.jsonl").read_text().splitlines()]
stations = list(manifest["longitude_latitude"])
expected = {
    (s, h, m) for s in manifest["starts"] for h in [None, *stations] for m in manifest["methods"]
}
assert len(rows) == len(expected) == 60
assert {(r["start_hour"], r["held_station"], r["method"]) for r in rows} == expected
paired = {}
for r in rows:
    n = r["count"]
    assert 0 < n <= 36 and r["n_train"] > 0
    assert all(len(r[k]) == n for k in ("hours", "stations", "observed", "mean", "variance"))
    assert all(72 <= h < 84 for h in r["hours"])
    assert all(s in stations for s in r["stations"])
    if r["held_station"] is not None:
        assert set(r["stations"]) == {r["held_station"]}
        assert r["n_train"] <= 144 and n <= 12
    key = (r["start_hour"], r["held_station"])
    truth = (r["hours"], r["stations"], r["observed"], r["n_train"])
    assert paired.setdefault(key, truth) == truth
    assert all(math.isfinite(v) for k in ("mean", "observed", "variance") for v in r[k])
    assert all(v > 0 for v in r["variance"])
    errors = [p - y for p, y in zip(r["mean"], r["observed"], strict=False)]
    assert math.isclose(r["rmse"], math.sqrt(sum(e * e for e in errors) / n))
    assert math.isclose(r["mae"], sum(abs(e) for e in errors) / n)
    nlpd = (
        sum(
            0.5 * (math.log(2 * math.pi * v) + e * e / v)
            for e, v in zip(errors, r["variance"], strict=False)
        )
        / n
    )
    assert math.isclose(r["nlpd"], nlpd, rel_tol=1e-8, abs_tol=1e-8)
    coverage = (
        sum(abs(e) <= 1.96 * math.sqrt(v) for e, v in zip(errors, r["variance"], strict=False)) / n
    )
    assert math.isclose(r["coverage"], coverage)
    assert math.isfinite(r["elapsed_seconds"]) and r["elapsed_seconds"] >= 0
fields = [
    "start_hour",
    "held_station",
    "method",
    "n_train",
    "count",
    "rmse",
    "mae",
    "nlpd",
    "coverage",
    "elapsed_seconds",
]
with (root / "beijing_spatial_summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
print("Verified 60 geographic space-time forecasting and station-transfer experiments")
