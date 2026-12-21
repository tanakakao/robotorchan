"""Validate a real installed robotorchan distribution, not an editable checkout."""

from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import platform
import sys
import sysconfig
import tomllib
from importlib.metadata import distribution, version
from pathlib import Path

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from torch.distributions import Uniform

import robotorchan
from robotorchan.configuration import (
    build_component,
    configuration_schema,
    list_configuration_kinds,
)
from robotorchan.models import SingleTaskGP
from robotorchan.optim import optimize_acqf
from robotorchan.sensitivity import sobol_indices
from robotorchan.uq import propagate_uncertainty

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
    "sensitivity",
    "study",
    "temporal",
    "uncertainty",
    "uq",
    "workflow",
)


def main() -> None:
    """Check installed metadata, public imports, and a small native BO workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pyproject", type=Path)
    parser.add_argument("--tree", action="store_true")
    parser.add_argument("--runtime-extras", action="store_true")
    parser.add_argument("--report", type=Path)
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

    benchmark_groups = ("physics", "temporal", "decoupled", "comparative", "empirical")
    benchmark_modules = []
    for group in benchmark_groups:
        package = importlib.import_module(f"robotorchan.benchmarks.{group}")
        modules = tuple(pkgutil.iter_modules(package.__path__, prefix=f"{package.__name__}."))
        assert modules, group
        for entry in modules:
            module = importlib.import_module(entry.name)
            assert Path(module.__file__).resolve().is_relative_to(root), entry.name
            benchmark_modules.append(entry.name)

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

    model.eval()
    propagated = propagate_uncertainty(model, train_X, include_model_uncertainty=True)
    assert torch.isfinite(propagated.mean)
    assert torch.isfinite(propagated.variance)
    assert propagated.variance >= 0
    zero = train_X.new_tensor(0.0)
    sensitivity = sobol_indices(lambda x: x[:, 0], Uniform(zero, zero + 1), n_samples=128, seed=17)
    assert torch.isfinite(sensitivity.first_order).all()
    torch.testing.assert_close(sensitivity.total_order, train_X.new_ones(1), rtol=0.15, atol=0.0)

    # Exercise the installed wheel as an external JSON configuration consumer.
    descriptor = {
        "version": 1,
        "kind": "model",
        "type": "SingleTaskGP",
        "params": {"train_X": train_X.tolist(), "train_Y": train_Y.tolist()},
    }
    assert "model" in list_configuration_kinds()
    json.dumps(configuration_schema("model", "SingleTaskGP"), allow_nan=False)
    configured = build_component(json.loads(json.dumps(descriptor)))
    assert type(configured) is type(model)
    torch.testing.assert_close(configured.raw_train_X, train_X)

    if args.tree or args.runtime_extras:
        from robotorchan.models import RandomForestSurrogate

        forest = RandomForestSurrogate(train_X, train_Y, n_estimators=3, random_state=17)
        forest.fit()
        assert torch.isfinite(forest.posterior(train_X[:2]).mean).all()

    if args.runtime_extras:
        import networkx as nx

        from robotorchan.causal import CausalGraph
        from robotorchan.models import NGBoostSurrogate, SaasFullyBayesianSingleTaskGP
        from robotorchan.optim.backends import optimize_acqf_cmaes
        from robotorchan.study import create_study

        graph = CausalGraph.from_networkx(nx.DiGraph([("X", "Y")]))
        assert set(graph.to_networkx().edges) == {("X", "Y")}

        study = create_study(search_space={"x": (0.0, 1.0)}, seed=17)
        trial = study.ask()
        study.tell(trial, 1.0)
        frame = study.trials_dataframe()
        assert len(frame) == 1 and frame["value"].iloc[0] == 1.0

        ngboost = NGBoostSurrogate(
            train_X, train_Y, n_estimators=20, random_state=17, verbose=False
        )
        ngboost.fit()
        prediction = ngboost.posterior(train_X[:2])
        assert prediction.mean.shape == (2, 1)
        assert torch.isfinite(prediction.mean).all()
        assert torch.isfinite(prediction.variance).all()

        cma_candidate, cma_score = optimize_acqf_cmaes(
            acquisition, bounds, q=2, population_size=4, max_generations=2, seed=17
        )
        assert cma_candidate.shape == (2, 1)
        assert ((cma_candidate >= bounds[0]) & (cma_candidate <= bounds[1])).all()
        assert torch.isfinite(cma_score).all()

        # Constructor smoke only; NUTS execution remains covered by the specialist CI.
        saas = SaasFullyBayesianSingleTaskGP(train_X, train_Y)
        assert saas.supports_fit and not saas.supports_mll
        assert torch.equal(saas.raw_train_X, train_X)

    optional_versions = {}
    if args.runtime_extras:
        for name in ("scikit-learn", "networkx", "pandas", "ngboost", "cmaes", "numpyro"):
            optional_versions[name] = version(name)

    report = json.dumps(
        {
            "python": sys.version,
            "platform": platform.platform(),
            "package": installed.version,
            "package_path": str(root),
            "torch": version("torch"),
            "botorch": version("botorch"),
            "gpytorch": version("gpytorch"),
            "extras": sorted(extras),
            "configuration_smoke": True,
            "tree_smoke": args.tree or args.runtime_extras,
            "runtime_extras_smoke": args.runtime_extras,
            "optional_versions": optional_versions,
            "public_packages": list(PUBLIC_PACKAGES),
            "benchmark_modules": sorted(benchmark_modules),
        },
        indent=2,
    )
    if args.report is not None:
        args.report.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
