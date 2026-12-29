"""Check that the paired input models optimize the same feasible physical pool."""

import json
import subprocess
import sys
from pathlib import Path

import torch


def test_paired_firing_inputs(tmp_path):
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "firing.json"
    subprocess.run(
        [
            sys.executable,
            str(root / "benchmarks/functional/firing_input.py"),
            "--seeds",
            "1",
            "--budget",
            "2",
            "--output",
            str(output),
        ],
        check=True,
    )
    rows = json.loads(output.read_text())
    assert len(rows) == 3
    assert len({tuple(row["selected"][:8]) for row in rows}) == 1
    assert len({row["optimal_loss"] for row in rows}) == 1
    assert len({row["regret"][0] for row in rows}) == 1
    controls = torch.quasirandom.SobolEngine(3, scramble=True, seed=0).draw(76, dtype=torch.double)
    for row in rows:
        selected = row["selected"]
        assert len(set(selected)) == len(selected) == 10
        temperatures = 800 + 400 * controls[selected]
        assert temperatures.max() <= 1180
        assert temperatures.diff().abs().max() <= 300
        assert ((controls[selected] @ controls.new_tensor([0.25, 0.5, 0.25])) <= 0.75).all()
        regret = row["regret"]
        assert len(regret) == 3 and regret[0] >= regret[1] >= regret[2] >= 0
