"""Public builder, workflow, descriptor and fitted-state integration."""

import json
import runpy
from pathlib import Path

import pytest
import torch
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.configuration import (
    ConfigurationError,
    build_component,
    check_workflow_config,
    configuration_schema,
)
from robotorchan.discovery import configuration_coverage, describe_component
from robotorchan.functional import FunctionalBasis, FunctionalData, make_functional_output_gp
from robotorchan.models import create_model
from robotorchan.study.search_space import SearchSpace
from robotorchan.workflow import ProblemSpec, SelectionStatus
from robotorchan.workflow.functional import FunctionalStudy


def config(kind, name, **params):
    return json.loads(json.dumps(dict(version=1, kind=kind, type=name, params=params)))


@pytest.fixture
def data():
    t = torch.linspace(0, 1, 7, dtype=torch.double)
    x = t[::2, None]
    curves = FunctionalData(t, x * t + x.square(), units=("K",))
    basis = FunctionalBasis.fit_fpca(t, curves.values[..., 0], 2)
    return x, curves, basis


@pytest.mark.parametrize(
    "kind,names",
    [
        ("model", ["FunctionalInputGP", "FunctionalOutputGP", "FunctionToFunctionGP"]),
        ("acquisition", ["CurveImprovement", "qFunctionalVariance", "CurveKnowledgeGradient"]),
    ],
)
def test_discovery_and_schema(kind, names):
    report = configuration_coverage(kind)
    for name in names:
        assert name in report["direct"]
        info = describe_component(kind, name)
        assert info["metadata"]["capabilities"]
        json.dumps(configuration_schema(kind, name), allow_nan=False)
        for alias in info["aliases"]:
            assert describe_component(kind, alias)["canonical_name"] == name


def test_configured_models_and_acquisitions(data):
    x, curves, basis = data
    refs = {"x": x, "y": curves, "basis": basis}
    rx, ry, rb = ({"$ref": key} for key in refs)
    cfg = config("model", "FunctionalOutputGP", train_X=rx, outputs=ry, basis=rb)
    decoded = build_component(cfg, references=refs)
    for model in (
        make_functional_output_gp(x, curves, basis=basis),
        create_model("make_functional_output_gp", x, curves, basis=basis),
    ):
        torch.testing.assert_close(model.posterior(x).mean, decoded.posterior(x).mean)
    with pytest.raises(ConfigurationError, match="functional_basis"):
        build_component(cfg, references={**refs, "basis": x})
    scalar = build_component(
        config("model", "FunctionalInputGP", inputs=ry, train_Y=rx), references=refs
    )
    paired = build_component(
        config("model", "FunctionToFunctionGP", inputs=ry, outputs=ry, output_basis=rb),
        references=refs,
    )
    profiles = curves.values[..., 0]
    assert scalar.posterior(profiles).mean.shape == x.shape
    assert paired.posterior(profiles).mean.shape == profiles.shape
    grid = curves.grid.tolist()
    obj = config("objective", "CurveObjective", grid=grid, target=grid)
    acq = build_component(
        config("acquisition", "CurveImprovement", model={"$ref": "gp"}, objective=obj),
        references={"gp": decoded},
    )
    assert acq(x[:1]).isfinite().all()
    coord = make_functional_output_gp(x, curves)
    for name, extra in (
        ("qFunctionalVariance", {"coordinates": True, "reference_points": rx}),
        ("CurveKnowledgeGradient", {"decisions": rx, "target": grid}),
    ):
        acq = build_component(
            config(
                "acquisition", name, model={"$ref": "gp"}, grid=grid, noise_variance=0.01, **extra
            ),
            references={**refs, "gp": coord},
        )
        assert acq(x[:1]).isfinite().all()


def test_workflow_contract():
    def check(acq, model="FunctionalOutputGP", **opts):
        spec = ProblemSpec("bayesian_optimization", structured_output=True, **opts)
        return check_workflow_config(spec, model=model, acquisition=acq, optimizer="botorch").status

    assert check("CurveImprovement") == SelectionStatus.CONDITIONAL
    assert check("CurveImprovement", "SingleTaskGP") == SelectionStatus.INCOMPATIBLE
    assert check("CurveKnowledgeGradient", q=2) == SelectionStatus.INCOMPATIBLE
    assert check("CurveImprovement", multi_fidelity=True) == SelectionStatus.INCOMPATIBLE


def test_fixed_draw_and_history_replay(data, tmp_path):
    x, curves, basis = data

    def row(i):
        return FunctionalData(curves.grid, curves.values[i : i + 1], units=("K",))

    run = FunctionalStudy(SearchSpace({"x": (0.0, 1.0)}), row(0), basis, seed=17)
    for i in range(3):
        trial = run.ask()
        run.tell(
            trial, row(i), cost=2, source_ref=f"sensor/{i}", constraint_residuals={"band": -0.2}
        )
    fitted = run.fit()
    dest = tmp_path / "snapshot"
    run.save(dest)
    copy = FunctionalStudy.load(dest)
    assert copy.study.trials == run.study.trials
    assert copy.descriptor() == run.descriptor()
    torch.testing.assert_close(copy.measurement(1).values, row(1).values)
    left, right = fitted.posterior(x), copy.model.posterior(x)
    torch.testing.assert_close(left.mean, right.mean)
    torch.testing.assert_close(left.variance, right.variance)

    def draw(p):
        return SobolQMCNormalSampler(torch.Size([16]), seed=8)(p)

    torch.testing.assert_close(draw(left), draw(right))
    assert copy.ask().params == pytest.approx(dict(run.ask().params))
    with (dest / "curves.pt").open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError, match="digest"):
        FunctionalStudy.load(dest)


def test_pending_and_bad_units(data, tmp_path):
    _, curves, basis = data
    target = FunctionalData(curves.grid, curves.values[:1], units=("K",))
    run = FunctionalStudy(SearchSpace({"x": (0.0, 1.0)}), target, basis)
    pending = run.ask()
    with pytest.raises(ValueError, match="units"):
        run.tell(pending, FunctionalData(curves.grid, target.values, units=("V",)))
    dest = tmp_path / "history"
    run.save(dest)
    restored = FunctionalStudy.load(dest)
    assert restored.model is None
    with pytest.raises(ValueError, match="pending"):
        restored.ask()
    restored.tell(pending, target)
    assert restored.study.best_value == 0
    path = dest / "manifest.json"
    doc = json.loads(path.read_text())
    doc["rank"] += 1
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="descriptor"):
        FunctionalStudy.load(dest)


def test_external_configured_study():
    result = runpy.run_path(str(Path(__file__).parents[2] / "examples" / "functional_workflow.py"))[
        "main"
    ]()
    assert len(result.study.trials) == 4
    assert result.model is None


def test_configured_geometry_and_study_contracts(data):
    from robotorchan.functional import FunctionalKernel
    from robotorchan.objectives import CurveObjective

    _, curves, basis = data
    t = curves.grid
    target = FunctionalData(t, curves.values[:1], units=curves.units)
    grid = {"$ref": "t"}
    refs = {"t": t, "target": target, "basis": basis, "y": target.values[0, :, 0]}
    kernel = config("kernel", "FunctionalKernel", grid=grid, derivative_scale=0.3)
    objective = config("objective", "CurveObjective", grid=grid, target={"$ref": "y"})
    study = config(
        "functional_study",
        "FunctionalStudy",
        target={"$ref": "target"},
        basis={"$ref": "basis"},
        seed=17,
        search_space=config("search_space", "SearchSpace", bounds={"power": [0, 1]}),
    )
    for item in (kernel, objective, study):
        schema = configuration_schema(item["kind"], item["type"])
        assert schema["properties"]["type"]["const"] == item["type"]
    profiles = curves.values[..., 0]
    expected = FunctionalKernel(grid=t, derivative_scale=0.3)
    actual = build_component(kernel, references=refs)
    torch.testing.assert_close(actual(profiles).to_dense(), expected(profiles).to_dense())
    torch.testing.assert_close(
        build_component(objective, references=refs)(profiles),
        CurveObjective.from_target(target)(profiles),
    )
    direct = FunctionalStudy(SearchSpace({"power": (0.0, 1.0)}), target, basis, seed=17)
    restored = build_component(study, references=refs)
    assert direct.ask().params == restored.ask().params
    with pytest.raises(ConfigurationError, match="functional_input"):
        build_component(study, references={**refs, "target": t})
