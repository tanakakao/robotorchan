"""Validate a real installed robotorchan distribution, not an editable checkout."""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import sysconfig
import tomllib
from importlib.metadata import distribution, version
from pathlib import Path

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler

import robotorchan
from robotorchan.models import SingleTaskGP
from robotorchan.optim import optimize_acqf

PUBLIC_PACKAGES = (
    "acquisition",
    "benchmarks",
    "causal",
    "models",
    "objectives",
    "optim",
    "physics",
    "reduction",
    "semantics",
    "study",
    "temporal",
    "uncertainty",
    "workflow",
)


def main() -> None:
    """Check installed metadata, public imports, and a small native BO workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pyproject", type=Path)
    parser.add_argument("--tree", action="store_true")
    args = parser.parse_args()
    with args.pyproject.open("rb") as stream:
        project = tomllib.load(stream)["project"]

    installed = distribution("robotorchan")
    root = Path(robotorchan.__file__).resolve().parent
    purelib = Path(sysconfig.get_path("purelib")).resolve()
    assert root.is_relative_to(purelib), (root, purelib)
    assert root == Path(installed.locate_file("robotorchan")).resolve()
    assert robotorchan.__version__ == installed.version == project["version"]
    assert installed.metadata["Requires-Python"] == project["requires-python"]
    extras = set(installed.metadata.get_all("Provides-Extra") or [])
    assert extras == set(project["optional-dependencies"]), extras
    assert (root / "py.typed").is_file()

    for name in PUBLIC_PACKAGES:
        module = importlib.import_module(f"robotorchan.{name}")
        assert Path(module.__file__).resolve().is_relative_to(root)
        for symbol in module.__all__:
            assert hasattr(module, symbol), (name, symbol)

    torch.set_num_threads(1)
    torch.manual_seed(17)
    train_X = torch.linspace(0.1, 0.9, 8, dtype=torch.double).unsqueeze(-1)
    train_Y = -(train_X - 0.6).square()
    model = SingleTaskGP(train_X, train_Y)
    model.fit(optimizer_kwargs={"options": {"maxiter": 3}})
    posterior = model.posterior(train_X[:2])
    assert posterior.mean.shape == (2, 1)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
    acquisition = qLogExpectedImprovement(
        model=model,
        best_f=train_Y.max(),
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=17),
    )
    bounds = train_X.new_tensor([[0.0], [1.0]])
    candidate, score = optimize_acqf(
        acquisition, bounds, q=2, optimizer="sobol", raw_samples=16, seed=17
    )
    assert candidate.shape == (2, 1)
    assert ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()
    assert torch.isfinite(score).all()

    if args.tree:
        from robotorchan.models import RandomForestSurrogate

        forest = RandomForestSurrogate(train_X, train_Y, n_estimators=3, random_state=17)
        forest.fit()
        assert torch.isfinite(forest.posterior(train_X[:2]).mean).all()

    print(
        json.dumps(
            {
                "python": sys.version,
                "platform": platform.platform(),
                "package": installed.version,
                "package_path": str(root),
                "torch": version("torch"),
                "botorch": version("botorch"),
                "gpytorch": version("gpytorch"),
                "extras": sorted(extras),
                "tree_smoke": args.tree,
                "public_packages": list(PUBLIC_PACKAGES),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
