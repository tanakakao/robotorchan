import itertools
import json
import math
from pathlib import Path

from robotorchan.benchmarks.physical_bo import METHODS, SCENARIOS
from robotorchan.benchmarks.physical_bo_report import summarize_physical_bo

root = Path("physics-bo-output")
rows = [json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines()]
expected = set(itertools.product(SCENARIOS, METHODS, range(5)))
assert len(rows) == len(expected) == 75
assert {(r["scenario"], r["method"], r["seed"]) for r in rows} == expected
for r in rows:
    assert r["rounds"] == 8 and r["num_candidates"] == 41
    assert r["num_samples"] == 128 and r["fit_steps"] == 0
    assert len(set(r["initial_indices"] + r["selected_indices"])) == 11
    assert len(r["regret_curve"]) == 9
    assert all(math.isfinite(v) and v >= 0 for v in r["regret_curve"])
    assert all(a >= b for a, b in itertools.pairwise(r["regret_curve"]))
    assert r["simple_regret"] == r["regret_curve"][-1]
    assert math.isfinite(r["cumulative_regret"]) and r["cumulative_regret"] >= r["simple_regret"]
    assert math.isfinite(r["seconds"]) and r["seconds"] >= 0
    if r["method"] == "colabo":
        assert 1 - 1e-8 <= r["mean_ess"] <= 128 + 1e-8
    else:
        assert r["mean_ess"] is None
summary = json.loads((root / "summary.json").read_text())
assert summary == summarize_physical_bo(rows)
assert len(summary) == 15 and all(r["n_seeds"] == 5 for r in summary)
print("Verified 75 paired physical BO trials")
print((root / "summary.json").read_text())
