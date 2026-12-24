"""Configuration-to-native acquisition and optimization contracts."""

import json

import pytest
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.objective import LinearMCObjective
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.configuration import (
    ConfigurationError,
    build_component,
    configuration_schema,
    list_configurable_components,
    validate_config,
)
from robotorchan.models import SingleTaskGP
from robotorchan.optim import CandidateConstraints, MixedVariableSpace, optimize_acqf
from robotorchan.optim.capabilities import OPTIMIZER_CAPABILITIES
from robotorchan.optim.factory import list_optimizers
from robotorchan.optim.strategies.sobol import SobolSearchStrategy


def _config(kind, name, **params):
    return {"version": 1, "kind": kind, "type": name, "params": params}


def _ref(name):
    return {"$ref": name}


def test_mc_acquisition_native_parity():
    X = torch.linspace(0, 1, 6, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(X, X.sin())
    sampler = _config("sampler", "SobolQMCNormalSampler", sample_shape=[32], seed=7)
    objective = _config("objective", "LinearMCObjective", weights=_ref("weights"))
    config = _config(
        "acquisition",
        "qLogExpectedImprovement",
        model=_ref("model"),
        best_f=0.5,
        sampler=sampler,
        objective=objective,
    )
    weights = torch.ones(1, dtype=torch.double)
    acq = build_component(config, references={"model": model, "weights": weights})
    direct = qLogExpectedImprovement(
        model,
        best_f=0.5,
        sampler=SobolQMCNormalSampler(torch.Size([32]), seed=7),
        objective=LinearMCObjective(weights),
    )
    assert type(acq) is type(direct)
    torch.testing.assert_close(acq(X[:2].unsqueeze(0)), direct(X[:2].unsqueeze(0)))


@pytest.mark.parametrize("literal", [False, True])
def test_mixed_constrained_optimizer_parity(literal):
    from botorch.acquisition.acquisition import AcquisitionFunction

    class SumAcquisition(AcquisitionFunction):
        def __init__(self):
            torch.nn.Module.__init__(self)

        def forward(self, X):
            return X.sum(dim=(-1, -2))

    bounds = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.double)
    indices = torch.tensor([0])
    coefficients = torch.ones(1, dtype=torch.double)
    acq = SumAcquisition()
    refs = {"bounds": bounds, "indices": indices, "coefficients": coefficients}
    space = _config(
        "variable_space",
        "MixedVariableSpace",
        bounds=_ref("bounds"),
        categorical_values={"1": [0, 2]},
    )
    constraints = _config(
        "constraint",
        "CandidateConstraints",
        inequality_constraints=[
            {"indices": _ref("indices"), "coefficients": _ref("coefficients"), "rhs": 0.2}
        ],
    )
    if literal:
        constraints["params"]["inequality_constraints"] = [
            {"indices": [0], "coefficients": [1.0], "rhs": 0.2}
        ]
    config = _config(
        "optimizer",
        "sobol",
        q=2,
        raw_samples=64,
        seed=11,
        variable_space=space,
        constraints=constraints,
    )
    optimizer = build_component(config, references=refs)
    direct_space = MixedVariableSpace(bounds, categorical_values={1: [0, 2]})
    direct_constraints = CandidateConstraints(
        inequality_constraints=((indices, coefficients, 0.2),)
    )
    expected = optimize_acqf(
        acq,
        q=2,
        optimizer="sobol",
        raw_samples=64,
        seed=11,
        variable_space=direct_space,
        constraints=direct_constraints,
    )
    actual = optimizer(acq)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference)
    assert torch.all(actual[0][:, 0] >= 0.2)
    assert torch.all((actual[0][:, 1] == 0) | (actual[0][:, 1] == 2))


def test_strategy_and_dispatcher_contracts():
    assert set(list_configurable_components("optimizer")) <= set(list_optimizers())
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    strategy = build_component(
        _config("search_strategy", "SobolSearchStrategy", bounds=_ref("b"), seed=5),
        references={"b": bounds},
    )
    assert type(strategy) is SobolSearchStrategy
    assert strategy.seed == 5
    assert set(OPTIMIZER_CAPABILITIES) <= set(list_configurable_components("optimizer"))
    for name in OPTIMIZER_CAPABILITIES:
        configured = build_component(_config("optimizer", name))
        assert configured.keywords["optimizer"] == name
    json.dumps(configuration_schema("optimizer", "sobol"), allow_nan=False)


@pytest.mark.parametrize("key", ["01", "-1", "1.0", "x"])
def test_invalid_dimension_keys(key):
    config = _config("optimizer", "sobol", categorical_values={key: [0, 1]})
    with pytest.raises(ConfigurationError, match="canonical nonnegative"):
        validate_config(config)


def test_invalid_constraint_and_callback():
    config = _config(
        "constraint",
        "CandidateConstraints",
        inequality_constraints=[{"indices": [0, 1], "coefficients": [1.0], "rhs": 0.2}],
    )
    with pytest.raises(ConfigurationError, match="equal nonzero lengths"):
        validate_config(config)
    config = _config("optimizer", "sobol", nonlinear_inequality_constraints="eval")
    with pytest.raises(ConfigurationError, match="unknown fields"):
        validate_config(config)


def test_literal_linear_constraints_match_native_and_reference_forms():
    config = _config(
        "constraint",
        "CandidateConstraints",
        inequality_constraints=[
            {"indices": [0, 1], "coefficients": [1.0, 1.0], "rhs": 0.5},
            {"indices": [0, 1, 2], "coefficients": [-1.0, -1.0, -1.0], "rhs": -1.0},
        ],
        equality_constraints=[
            {"indices": [[0, 0], [1, 0]], "coefficients": [1.0, 1.0], "rhs": 1.0},
        ],
    )
    actual = build_component(json.loads(json.dumps(config)))
    for entries, expected in (
        (actual.inequality_constraints, config["params"]["inequality_constraints"]),
        (actual.equality_constraints, config["params"]["equality_constraints"]),
    ):
        for (indices, coefficients, rhs), item in zip(entries, expected, strict=True):
            torch.testing.assert_close(indices, torch.tensor(item["indices"], dtype=torch.long))
            torch.testing.assert_close(
                coefficients, torch.tensor(item["coefficients"], dtype=torch.double)
            )
            assert rhs == item["rhs"]
            assert indices.device.type == coefficients.device.type == "cpu"


@pytest.mark.parametrize(
    ("indices", "coefficients"),
    [
        ([], []),
        ([True], [1.0]),
        ([-1], [1.0]),
        ([0.0], [1.0]),
        ([[0, 1], [1]], [1.0, 1.0]),
        ([0, [1, 0]], [1.0, 1.0]),
        ([0], [float("nan")]),
        ([0], [True]),
        ([0], {"$ref": "coefficients"}),
    ],
)
def test_invalid_literal_constraints(indices, coefficients):
    config = _config(
        "constraint",
        "CandidateConstraints",
        equality_constraints=[{"indices": indices, "coefficients": coefficients, "rhs": 0.0}],
    )
    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_literal_bounds_weights_and_initial_conditions():
    weights = build_component(_config("objective", "LinearMCObjective", weights=[0.3, 0.7]))
    torch.testing.assert_close(weights.weights, torch.tensor([0.3, 0.7], dtype=torch.double))
    bounds = [[0.0, 0.0], [1.0, 2.0]]
    space = build_component(
        _config("variable_space", "MixedVariableSpace", bounds=bounds, integer_dims=[1])
    )
    torch.testing.assert_close(space.bounds, torch.tensor(bounds, dtype=torch.double))
    optimizer = build_component(
        _config(
            "optimizer",
            "botorch",
            bounds=bounds,
            q=1,
            batch_initial_conditions=[[[0.5, 1.0]]],
        )
    )
    assert optimizer.keywords["batch_initial_conditions"].shape == (1, 1, 2)
    torch.testing.assert_close(optimizer.keywords["bounds"], space.bounds)


def test_temporal_optimizer_contract():
    from robotorchan.optim.dynamic import optimize_acqf_at_time

    model = SingleTaskGP(
        torch.tensor([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]], dtype=torch.double),
        torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.double),
    )
    acq = qLogExpectedImprovement(model, best_f=1.0)
    descriptor = _config(
        "optimizer",
        "optimize_acqf_at_time",
        acq_function=_ref("acq"),
        bounds=[[0.0, 0.0], [1.0, 1.0]],
        decision_time=0.5,
        target_time=0.75,
        optimizer="sobol",
        raw_samples=16,
        seed=7,
    )
    configured = build_component(descriptor, references={"acq": acq})
    assert configured.func is optimize_acqf_at_time
    assert configured.keywords["acq_function"] is acq
    assert configured.keywords["target_time"] == 0.75
    assert configured.keywords["optimizer"] == "sobol"
    with pytest.raises(ConfigurationError, match="missing fields"):
        build_component(_config("optimizer", "optimize_acqf_at_time"))
