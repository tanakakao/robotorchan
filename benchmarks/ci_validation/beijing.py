import csv
import json
import math
from collections import defaultdict
from pathlib import Path

root = Path("temporal-output")
manifest = json.loads((root / "beijing_manifest.json").read_text())
blocks = [json.loads(line) for line in (root / "beijing.jsonl").read_text().splitlines()]
expected = {
    (s, m, c)
    for s in manifest["starts"]
    for m in manifest["methods"]
    for c in ("native", "asynchronous")
}
assert len(blocks) == len(expected) == 18
assert {(r["start_hour"], r["method"], r["missing"]) for r in blocks} == expected
groups = defaultdict(list)
counts = {}
for block in blocks:
    assert len(block["stations"]) == 3
    assert all(len(block[k]) == 12 for k in ("observed", "mean", "variance"))
    assert math.isfinite(block["elapsed_seconds"]) and block["elapsed_seconds"] >= 0
    for j, row in enumerate(block["stations"]):
        assert row["station"] == manifest["stations"][j]
        assert 0 <= row["count"] <= 12 and 0 < row["train_count"] <= 72
        key = (block["start_hour"], block["missing"], row["station"])
        count = (row["count"], row["train_count"])
        assert counts.setdefault(key, count) == count
        errors = []
        for obs, mean, var in zip(
            block["observed"], block["mean"], block["variance"], strict=False
        ):
            assert len(obs) == len(mean) == len(var) == 3
            assert math.isfinite(mean[j]) and math.isfinite(var[j]) and var[j] >= 0
            if obs[j] is not None:
                errors.append(mean[j] - obs[j])
        assert len(errors) == row["count"]
        if errors:
            assert math.isclose(row["rmse"], math.sqrt(sum(e * e for e in errors) / len(errors)))
            assert math.isclose(row["mae"], sum(abs(e) for e in errors) / len(errors))
        if row["coverage"] is not None:
            assert 0 <= row["coverage"] <= 1
        groups[block["method"], block["missing"], row["station"]].append(row)
with (root / "beijing_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["method", "missing", "station", "count", "rmse", "mae", "coverage"])
    for key, group in sorted(groups.items()):
        scores = []
        for metric in ("rmse", "mae", "coverage"):
            valid = [r for r in group if r[metric] is not None and r["count"]]
            n = sum(r["count"] for r in valid)
            if not n:
                scores.append("")
            elif metric == "rmse":
                scores.append(math.sqrt(sum(r[metric] ** 2 * r["count"] for r in valid) / n))
            else:
                scores.append(sum(r[metric] * r["count"] for r in valid) / n)
        writer.writerow([*key, sum(r["count"] for r in group), *scores])
print("Verified 18 multistation forecasts and 54 station-level evaluations")
