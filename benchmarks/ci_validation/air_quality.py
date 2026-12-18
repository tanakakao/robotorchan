import csv
import json
import math
from collections import defaultdict
from pathlib import Path

root = Path("temporal-output")
manifest = json.loads((root / "air_quality_manifest.json").read_text())
blocks = [json.loads(line) for line in (root / "air_quality.jsonl").read_text().splitlines()]
rows = [dict(r, column=b["column"]) for b in blocks for r in b["horizons"]]
expected = {
    (s, c, m, h)
    for s in manifest["starts"]
    for c in manifest["columns"]
    for m in manifest["methods"]
    for h in range(1, 7)
}
assert len(rows) == len(expected) == 324
assert {(r["start_hour"], r["column"], r["method"], r["horizon_hours"]) for r in rows} == expected
groups = defaultdict(list)
for row in rows:
    assert 0 <= row["count"] <= row["origins"]
    for metric in ("rmse", "mae", "gaussian_nlpd", "coverage", "crps"):
        assert row[metric] is None or math.isfinite(row[metric])
    groups[row["column"], row["method"], row["horizon_hours"]].append(row)
with (root / "air_quality_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "column",
            "method",
            "horizon_hours",
            "count",
            "rmse",
            "mae",
            "gaussian_nlpd",
            "coverage",
            "crps",
        ]
    )
    for key, group in sorted(groups.items()):
        count = sum(r["count"] for r in group)
        scores = []
        for metric in ("rmse", "mae", "gaussian_nlpd", "coverage", "crps"):
            valid = [r for r in group if r[metric] is not None and r["count"]]
            n = sum(r["count"] for r in valid)
            if not n:
                scores.append("")
            elif metric == "rmse":
                scores.append(math.sqrt(sum(r[metric] ** 2 * r["count"] for r in valid) / n))
            else:
                scores.append(sum(r[metric] * r["count"] for r in valid) / n)
        writer.writerow([*key, count, *scores])
print(f"Verified {len(blocks)} real-data forecast blocks, {len(rows)} horizon records")
