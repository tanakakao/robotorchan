import csv
import json
import math
from collections import defaultdict
from pathlib import Path

root = Path("temporal-output")
manifest = json.loads((root / "beijing_manifest.json").read_text())
blocks = [json.loads(line) for line in (root / "beijing_missing.jsonl").read_text().splitlines()]
methods = ("linear", "independent_gp", "coregionalized_state_space")
expected = {(s, g, m) for s in manifest["starts"] for g in (6, 12) for m in methods}
assert len(blocks) == len(expected) == 18
assert {(b["start_hour"], b["gap_hours"], b["method"]) for b in blocks} == expected
groups = defaultdict(list)
targets = {}
for block in blocks:
    assert len(block["stations"]) == 3
    assert math.isfinite(block["elapsed_seconds"]) and block["elapsed_seconds"] >= 0
    for j, row in enumerate(block["stations"]):
        assert row["station"] == manifest["stations"][j]
        n = row["count"]
        assert 0 <= n <= block["gap_hours"]
        assert all(len(row[k]) == n for k in ("hours", "observed", "mean", "variance"))
        assert len(set(row["hours"])) == n
        assert all(24 + 4 * j <= h < 24 + 4 * j + block["gap_hours"] for h in row["hours"])
        key = (block["start_hour"], block["gap_hours"], row["station"])
        target = (row["hours"], row["observed"])
        assert targets.setdefault(key, target) == target
        assert all(math.isfinite(v) for k in ("observed", "mean", "variance") for v in row[k])
        assert all(v >= 0 for v in row["variance"])
        errors = [p - y for p, y in zip(row["mean"], row["observed"], strict=False)]
        if n:
            assert math.isclose(row["rmse"], math.sqrt(sum(e * e for e in errors) / n))
            assert math.isclose(row["mae"], sum(abs(e) for e in errors) / n)
            if block["method"] != "linear":
                covered = sum(
                    abs(e) <= 1.96 * math.sqrt(v)
                    for e, v in zip(errors, row["variance"], strict=False)
                )
                assert math.isclose(row["coverage"], covered / n)
            else:
                assert row["coverage"] is None
        else:
            assert all(row[k] is None for k in ("rmse", "mae", "coverage"))
        groups[block["gap_hours"], block["method"], row["station"]].append(row)
with (root / "beijing_missing_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["gap_hours", "method", "station", "count", "rmse", "mae", "coverage"])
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
print("Verified 18 sensor reconstruction experiments and 54 station-level evaluations")
