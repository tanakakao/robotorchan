import json
from pathlib import Path

root = Path("benchmark-output")
rows = [json.loads(line) for line in (root / "summary.jsonl").read_text().splitlines()]
assert len(rows) == 10
assert all(row["n_seeds"] == 2 for row in rows)
assert {row["cost"] for row in rows} == set(range(16, 21))
assert (root / "comparison.png").stat().st_size > 0
