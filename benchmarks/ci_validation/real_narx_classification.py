import csv
import json
import math
from pathlib import Path

root = Path("temporal-output")
rows = [
    json.loads(line) for line in (root / "real_narx_classification.jsonl").read_text().splitlines()
]
starts = (0, 24 * 60, 24 * 180)
horizons = (1, 3, 6)
expected = {
    (s, h, "regression", None, m)
    for s in starts
    for h in horizons
    for m in ("persistence", "linear_narx", "gp_nar", "gp_narx")
}
expected |= {
    (s, h, "classification", c, m)
    for s in starts
    for h in horizons
    for c in (2, 3)
    for m in ("frequency", "persistence", "gp_nar", "gp_narx")
}
assert len(rows) == len(expected) == 108
assert {
    (r["start_hour"], r["horizon"], r["task"], r.get("classes"), r["method"]) for r in rows
} == expected
paired = {}
for r in rows:
    n = r["count"]
    assert n > 0 and r["n_train"] >= 8
    assert all(len(r[k]) == n for k in ("decision_rows", "target_rows", "observed"))
    assert all(
        d >= 167 and t == d + r["horizon"] and t < 240
        for d, t in zip(r["decision_rows"], r["target_rows"], strict=False)
    )
    key = (r["start_hour"], r["horizon"])
    target = (r["decision_rows"], r["target_rows"], r["observed"], r["n_train"])
    assert paired.setdefault(key, target) == target
    assert math.isfinite(r["elapsed_seconds"]) and r["elapsed_seconds"] >= 0
    if r["task"] == "regression":
        assert len(r["mean"]) == n
        errors = [p - y for p, y in zip(r["mean"], r["observed"], strict=False)]
        assert math.isclose(r["rmse"], math.sqrt(sum(e * e for e in errors) / n))
        assert math.isclose(r["mae"], sum(abs(e) for e in errors) / n)
        for k in ("nlpd", "coverage"):
            assert r[k] is None or math.isfinite(r[k])
    else:
        c = r["classes"]
        assert len(r["labels"]) == len(r["probabilities"]) == n
        assert all(0 <= y < c for y in r["labels"])
        assert all(
            len(p) == c and all(0 <= v <= 1 for v in p) and math.isclose(sum(p), 1, abs_tol=1e-8)
            for p in r["probabilities"]
        )
        assert all(math.isfinite(r[k]) for k in ("accuracy", "nll", "brier", "rps", "ordinal_mae"))
        assert 0 <= r["accuracy"] <= 1
fields = sorted(
    {k for r in rows for k, v in r.items() if not isinstance(v, list) and k != "variance"}
)
with (root / "real_narx_classification_summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
print("Verified 36 NARX regression and 72 future classification experiments")
