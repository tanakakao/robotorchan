"""Check budget accounting and paired starts through the native benchmark entry points."""

import math
import runpy
from pathlib import Path

import torch


def test_native_paired_efficiency():
    root = Path(__file__).resolve().parents[2]
    benchmark = runpy.run_path(str(root / "benchmarks/functional/paired_efficiency.py"))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            bo = list(benchmark["bo"](0, 1, 0.005))
            al = list(benchmark["al"](0, 1, 1e-5))
    finally:
        torch.set_num_threads(threads)
    assert len(bo) == 2 and len(al) == 3
    for group in (bo, al):
        assert len({row["trace"][0][1] for row in group}) == 1
        for row in group:
            trace = row["trace"]
            assert len(trace) == len(row["choices"]) + 1
            assert trace[0][0] == 0 < trace[-1][0] <= 1 + 1e-9
            assert all(math.isfinite(error) and error >= 0 for _, error in trace)
            assert row["first_hit"] == next(
                (cost for cost, error in trace if error <= row["threshold"]), None
            )
    for row in al:
        used = set()
        for step, (design, mask) in enumerate(row["choices"]):
            nodes = range(9) if mask == 0 else range(mask - 1, 9, 4)
            readings = {(design, node) for node in nodes}
            assert design >= 8 and used.isdisjoint(readings)
            used.update(readings)
            cost = min(1, len(nodes) / 9 + 0.05)
            assert math.isclose(row["trace"][step + 1][0] - row["trace"][step][0], cost)
