import csv
import json
import math
from pathlib import Path

root = Path("temporal-output")
rows = [json.loads(line) for line in
        (root / "power_adaptation.jsonl").read_text().splitlines()]
starts = (24 * 30, 24 * 365)
expected = {("scaling", s, n, m) for s in starts for n in (128, 512, 1024)
            for m in ("exact", "ski", "svgp", "local", "state_space")}
expected |= {("online", s, None, m) for s in starts
             for m in ("full_refit", "window", "streaming", "elapsed")}
assert len(rows) == len(expected) == 38
assert {(r["task"], r["start_hour"], r.get("n_train"), r["method"])
        for r in rows} == expected
counts = {}
for r in rows:
    key = (r["task"], r["start_hour"], r.get("n_train"))
    assert counts.setdefault(key, r["count"]) == r["count"] > 0
    assert all(math.isfinite(r[k]) for k in ("rmse", "mae", "nlpd", "coverage"))
    assert 0 <= r["coverage"] <= 1
    assert all(math.isfinite(v) and v >= 0 for k, v in r.items()
               if k.endswith("_seconds"))
    if r["task"] == "scaling":
        assert 0 < r["n_observed"] <= r["n_train"]
    else:
        assert [b["hour"] for b in r["batches"]] == list(range(72, 144, 12))
        errors = []
        for b in r["batches"]:
            assert all(len(b[k]) == 12 for k in ("mean", "variance", "observed"))
            for y, p, v in zip(b["observed"], b["mean"], b["variance"], strict=False):
                assert math.isfinite(p) and math.isfinite(v) and v >= 0
                if y is not None:
                    errors.append(y - p)
        assert len(errors) == r["count"]
        assert math.isclose(r["rmse"], math.sqrt(sum(e*e for e in errors)/len(errors)))
fields = sorted({k for r in rows for k in r if k != "batches"})
with (root / "power_adaptation_summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
print("Verified 30 scaling and 8 online adaptation experiments")
