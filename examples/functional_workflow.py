"""Build a curve study, restore a trained GP and continue target matching."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from robotorchan.configuration import build_component
from robotorchan.functional import FunctionalBasis, FunctionalData
from robotorchan.workflow.functional import FunctionalStudy


def main():
    t = torch.linspace(0, 1, 17, dtype=torch.double)

    def measure(x):
        y = x * torch.sin(torch.pi * t) + x * x * torch.cos(2 * torch.pi * t)
        return FunctionalData(t, y[None], domain="time", grid_unit="s", units=("K",))

    basis = FunctionalBasis(
        t, torch.stack([torch.sin(torch.pi * t), torch.cos(2 * torch.pi * t)], -1)
    )
    config = {
        "version": 1,
        "kind": "functional_study",
        "type": "FunctionalStudy",
        "params": {
            "search_space": {
                "version": 1,
                "kind": "search_space",
                "type": "SearchSpace",
                "params": {"bounds": {"power": [0, 1]}},
            },
            "seed": 17,
            "target": {"$ref": "target"},
            "basis": {"$ref": "modes"},
        },
    }
    run = build_component(config, references={"target": measure(0.42), "modes": basis})
    for _ in range(3):
        trial = run.ask()
        run.tell(
            trial, measure(trial.params["power"]), cost=2.0, source_ref=f"sensor/{trial.number}"
        )
    run.fit()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint"
        run.save(path)
        resumed = FunctionalStudy.load(path)
        trial = resumed.ask()
        resumed.tell(
            trial, measure(trial.params["power"]), cost=2.0, source_ref=f"sensor/{trial.number}"
        )
        print("Initial best ISE", -run.study.best_value)
        print("Next power", trial.params["power"], "best ISE", -resumed.study.best_value)
        return resumed


if __name__ == "__main__":
    main()
