import csv
import json
import math
from pathlib import Path

root = Path("temporal-output")
rows = [json.loads(line) for line in (root / "real_temporal_al.jsonl").read_text().splitlines()]
starts = (0, 24 * 60, 24 * 180)
seeds = (10, 11, 12)
expected = {
    ("scalar", s, seed, None, m)
    for s in starts
    for seed in seeds
    for m in ("random", "uncertainty", "ivr")
}
expected |= {
    ("decoupled", s, seed, d, m)
    for s in starts
    for seed in seeds
    for d in (60, 72)
    for m in ("coupled", "cost_aware", "deadline_aware")
}
assert len(rows) == len(expected) == 81
assert {
    (r["task"], r["start_hour"], r["seed"], r.get("deadline_hour"), r["method"]) for r in rows
} == expected
flat = []
counts = {}
for r in rows:
    assert 0 <= r["spent"] <= r["budget"]
    assert math.isfinite(r["elapsed_seconds"]) and r["elapsed_seconds"] >= 0
    if r["task"] == "scalar":
        hours = r["selected_hours"]
        assert len(hours) == r["spent"] <= 4
        assert all(48 <= h < 72 for h in hours)
        assert len({(h - 48) // 6 for h in hours}) == len(hours)
        key = (r["start_hour"], "CO")
        assert counts.setdefault(key, r["count"]) == r["count"] > 0
        scores = [
            dict(
                output="CO",
                count=r["count"],
                rmse=r["rmse"],
                initial_rmse=r["initial_rmse"],
                coverage=r["coverage"],
            )
        ]
    else:
        paid, timely = r["paid"], r["timely"]
        hour = r["selected_hour"]
        assert hour in range(48, 72, 3)
        assert len(paid) == len(timely) == 2 and any(paid)
        assert r["spent"] == sum(c for c, p in zip((2, 1), paid, strict=False) if p)
        assert timely == [
            p and hour + d <= r["deadline_hour"] for p, d in zip(paid, (4, 1), strict=False)
        ]
        if r["method"] == "coupled":
            assert all(paid)
        scores = r["scores"]
        assert [s["output"] for s in scores] == ["CO", "temperature"]
    for score in scores:
        assert 0 <= score["count"] <= 24
        if score["count"]:
            assert all(math.isfinite(score[k]) for k in ("rmse", "initial_rmse", "coverage"))
            assert 0 <= score["coverage"] <= 1
        flat.append(
            dict(
                task=r["task"],
                start_hour=r["start_hour"],
                seed=r["seed"],
                method=r["method"],
                deadline_hour=r.get("deadline_hour"),
                budget=r["budget"],
                spent=r["spent"],
                elapsed_seconds=r["elapsed_seconds"],
                **score,
            )
        )
with (root / "real_temporal_al_summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
    writer.writeheader()
    writer.writerows(flat)
print("Verified 27 scalar and 54 decoupled real sensor replay experiments")
