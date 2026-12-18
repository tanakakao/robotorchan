import csv
import json
import math
from collections import defaultdict
from pathlib import Path

root = Path("temporal-output")
rows = [json.loads(line) for line in (root / "power_decomposition.jsonl").read_text().splitlines()]
expected = {(24 * d, m) for d in (30, 180, 365) for m in ("periodic", "locally_periodic")}
assert len(rows) == 6
assert {(r["start_hour"], r["method"]) for r in rows} == expected
with (root / "power_components.csv").open() as stream:
    components = list(csv.DictReader(stream))
assert len(components) == 1296
groups = defaultdict(list)
for row in components:
    key = (int(row["start_hour"]), row["method"])
    hour = int(row["hour"])
    assert key in expected and 0 <= hour < 216
    assert row["split"] == ("train" if hour < 168 else "test")
    values = [
        float(row[k])
        for k in (
            "baseline",
            "trend",
            "seasonal",
            "residual",
            "total",
            "trend_sd",
            "seasonal_sd",
            "residual_sd",
        )
    ]
    assert all(math.isfinite(v) for v in values)
    assert all(v >= 0 for v in values[5:])
    assert math.isclose(sum(values[:4]), values[4], rel_tol=1e-8, abs_tol=1e-8)
    if row["observed"]:
        assert math.isfinite(float(row["observed"]))
    groups[key].append(row)
for row in rows:
    key = (row["start_hour"], row["method"])
    group = groups[key]
    assert sorted(int(r["hour"]) for r in group) == list(range(216))
    errors = [
        (float(r["total"]) - float(r["observed"])) ** 2
        for r in group
        if r["split"] == "test" and r["observed"]
    ]
    assert len(errors) == row["count"] > 0
    assert math.isclose(math.sqrt(sum(errors) / len(errors)), row["rmse"])
print("Verified 6 decomposition fits and 1296 component trajectory records")
