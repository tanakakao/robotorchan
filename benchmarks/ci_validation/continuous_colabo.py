import itertools
import json
import math
from pathlib import Path

from robotorchan.benchmarks.continuous_colabo import METHODS, SCENARIOS
from robotorchan.benchmarks.continuous_colabo_report import summarize_continuous_colabo

root = Path("continuous-colabo-output")
rows = [json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines()]
expected = set(itertools.product(SCENARIOS, METHODS, range(5)))
assert len(rows) == len(expected) == 30
assert {(r["scenario"], r["method"], r["seed"]) for r in rows} == expected
for r in rows:
    assert r["rounds"] == 3 and r["num_samples"] == 16
    assert len(r["initial_points"]) == len(r["selected_points"]) == 3
    assert all(len(p) == 1 and 0 <= p[0] <= 1 for p in r["selected_points"])
    assert len(r["regret_curve"]) == 4
    assert all(math.isfinite(v) and v >= 0 for v in r["regret_curve"])
    assert all(a >= b for a, b in itertools.pairwise(r["regret_curve"]))
    assert r["simple_regret"] == r["regret_curve"][-1]
    assert math.isfinite(r["cumulative_regret"]) and r["cumulative_regret"] >= r["simple_regret"]
    assert math.isfinite(r["seconds"]) and r["seconds"] >= 0
    if r["method"] == "pathwise_neutral":
        assert math.isclose(r["mean_ess"], 16)
    elif r["method"] == "colabo":
        assert 1 - 1e-8 <= r["mean_ess"] <= 16 + 1e-8
    else:
        assert r["mean_ess"] is None
summary = json.loads((root / "summary.json").read_text())
assert summary == summarize_continuous_colabo(rows)
assert len(summary) == 6 and all(r["n_seeds"] == 5 for r in summary)
print("Verified 30 paired continuous ColaBO trials")
print((root / "summary.json").read_text())
