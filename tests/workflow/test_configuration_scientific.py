"""Scientific configuration preserves native procedures and result types."""

import json

import pytest
import torch
from gpytorch.kernels import ScaleKernel

from robotorchan.configuration import (
    ConfigurationError,
    build_component,
    configuration_schema,
    validate_config,
)
from robotorchan.sensitivity.morris import morris_indices
from robotorchan.uq.propagation import propagate_uncertainty


def _config(kind, name, /, **params):
    return {"version": 1, "kind": kind, "type": name, "params": params}


def _response(X):
    return X[..., 0] + 2 * X[..., 1]


def test_uq_and_sensitivity_native_parity():
    law = _config(
        "distribution",
        "Independent",
        base_distribution=_config("distribution", "Uniform", low=[0, 0], high=[1, 1]),
        reinterpreted_batch_ndims=1,
    )
    refs = {"response": _response}
    config = _config(
        "analysis",
        "propagate_uncertainty",
        model={"$ref": "response"},
        input_distribution=law,
        n_samples=32,
        seed=5,
    )
    run = build_component(json.loads(json.dumps(config)), references=refs)
    expected = propagate_uncertainty(_response, build_component(law), n_samples=32, seed=5)
    actual = run()
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.variance, expected.variance)

    bounds = [[0, 0], [1, 1]]
    run = build_component(
        _config(
            "analysis",
            "morris_indices",
            model={"$ref": "response"},
            bounds=bounds,
            n_trajectories=4,
            seed=5,
        ),
        references=refs,
    )
    expected = morris_indices(
        _response, torch.tensor(bounds, dtype=torch.double), n_trajectories=4, seed=5
    )
    torch.testing.assert_close(run().mu_star, expected.mu_star)


def test_gaussian_design_is_deferred():
    run = build_component(
        _config(
            "analysis",
            "gaussian_parameter_information_gain",
            sensitivity=[[1.0]],
            parameter_covariance=[[1.0]],
            observation_covariance=[[1.0]],
        )
    )
    assert callable(run)
    torch.testing.assert_close(run(), 0.5 * torch.log(torch.tensor(2.0, dtype=torch.double)))


def test_causal_and_temporal_configuration():
    graph = build_component(
        _config(
            "causal_graph", "CausalGraph", parents={"temperature": [], "yield": ["temperature"]}
        )
    )
    assert graph.parents_of("yield") == ("temperature",)
    intervention = build_component(
        _config("intervention", "HardIntervention", values={"temperature": 80})
    )
    assert intervention.values["temperature"] == 80
    kernel = build_component(
        _config("kernel", "make_temporal_kernel", kind="matern", lengthscale=2.0)
    )
    assert isinstance(kernel, ScaleKernel)
    torch.testing.assert_close(
        kernel.base_kernel.lengthscale, torch.full_like(kernel.base_kernel.lengthscale, 2.0)
    )


def test_physics_mean_and_callable_reference():
    mean = build_component(
        _config(
            "mean",
            "PhysicsMean",
            physical_model={"$ref": "physical"},
            coordinates=_config("coordinates", "AffinePhysicsCoordinates", input_scale=[2.0]),
        ),
        references={"physical": lambda X: X[..., 0]},
    )
    X = torch.tensor([[0.5]], dtype=torch.double)
    torch.testing.assert_close(mean(X), torch.ones(1, dtype=torch.double))
    config = _config("mean", "PhysicsMean", physical_model="os.system")
    with pytest.raises(ConfigurationError):
        validate_config(config)
    config["params"]["physical_model"] = {"$ref": "physical"}
    with pytest.raises(ConfigurationError, match="callable"):
        build_component(config, references={"physical": "os.system"})


def test_analysis_build_does_not_execute_model():
    def fail_if_called(X):
        raise AssertionError("not during build")

    config = _config("analysis", "local_sensitivity", model={"$ref": "model"}, X=[[0.0]])
    run = build_component(config, references={"model": fail_if_called})
    assert callable(run)
    json.dumps(configuration_schema("analysis", "local_sensitivity"), allow_nan=False)
