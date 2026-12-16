import csv
import json
import math
from pathlib import Path

root = Path("temporal-output")
manifest = json.loads((root / "hydraulic_manifest.json").read_text())
rows = [json.loads(line) for line in (root / "hydraulic_condition.jsonl").read_text().splitlines()]
expected = {
    (t, a, b, m)
    for t in manifest["targets"]
    for a, b in manifest["folds"]
    for m in manifest["methods"]
}
assert len(rows) == len(expected) == 45
assert {(r["target"], r["train_end"], r["test_end"], r["method"]) for r in rows} == expected
targets = {}
for r in rows:
    n = r["count"]
    assert n == 220 and r["n_train"] == 160
    assert r["test_cycles"] == list(range(r["train_end"], r["test_end"]))
    key = (r["target"], r["train_end"], r["test_end"])
    target = (r["test_cycles"], r["observed"], r["labels"], r["train_class_counts"])
    assert targets.setdefault(key, target) == target
    c = len(r["levels"])
    assert sum(r["train_class_counts"]) == 160
    assert sum(r["test_class_counts"]) == n
    assert all(len(r[k]) == n for k in ("mean", "observed", "labels", "predicted"))
    assert all(0 <= v < c for k in ("labels", "predicted") for v in r[k])
    assert all(
        math.isfinite(r[k]) for k in ("rmse", "mae", "accuracy", "ordinal_mae", "elapsed_seconds")
    )
    errors = [p - y for p, y in zip(r["mean"], r["observed"], strict=False)]
    assert math.isclose(r["rmse"], math.sqrt(sum(e * e for e in errors) / n))
    assert math.isclose(r["mae"], sum(abs(e) for e in errors) / n)
    assert math.isclose(
        r["accuracy"], sum(p == y for p, y in zip(r["predicted"], r["labels"], strict=False)) / n
    )
    assert math.isclose(
        r["ordinal_mae"],
        sum(abs(p - y) for p, y in zip(r["predicted"], r["labels"], strict=False)) / n,
    )
    if r["probabilities"] is not None:
        assert len(r["probabilities"]) == n
        assert all(
            len(p) == c and all(0 <= v <= 1 for v in p) and math.isclose(sum(p), 1, abs_tol=1e-8)
            for p in r["probabilities"]
        )
        assert all(math.isfinite(r[k]) for k in ("nll", "rps"))
    else:
        assert r["nll"] is None and r["rps"] is None
fields = [
    "target",
    "method",
    "train_end",
    "test_end",
    "n_train",
    "count",
    "rmse",
    "mae",
    "accuracy",
    "ordinal_mae",
    "nll",
    "rps",
    "elapsed_seconds",
    "train_class_counts",
    "test_class_counts",
]
with (root / "hydraulic_summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
print("Verified 45 blocked equipment condition estimation experiments")
