"""Final portable configuration coverage and representative execution checks."""

import json

import pytest
import torch

from robotorchan.configuration import (
    build_component,
    configuration_schema,
    list_configurable_components,
    list_configuration_kinds,
)
from robotorchan.discovery import describe_component, list_components


def config(kind, name, /, **params):
    return {"version": 1, "kind": kind, "type": name, "params": params}


@pytest.mark.parametrize("kind", list_configuration_kinds())
def test_all_contracts_export_schema(kind):
    for name in list_configurable_components(kind):
        schema = configuration_schema(kind, name)
        assert schema["properties"]["type"]["const"] == name
        assert f"{kind}.{name}" in schema["$defs"]
        json.dumps(schema, allow_nan=False)


@pytest.mark.parametrize("kind", ["model", "acquisition", "optimizer", "search_strategy"])
def test_portable_factory_inventory(kind):
    for name in list_configurable_components(kind):
        assert name in list_components(kind)
        assert describe_component(kind, name)["configuration_status"] == "supported"


def test_multiobjective_configuration():
    from botorch.acquisition.multi_objective.logei import (
        qLogNoisyExpectedHypervolumeImprovement,
    )

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]],
        )
    )
    model.eval()
    acq = build_component(
        config(
            "acquisition",
            "qLogNoisyExpectedHypervolumeImprovement",
            model={"$ref": "model"},
            ref_point=[-0.1, -0.1],
            X_baseline=[[0.0], [0.5], [1.0]],
            sampler=config("sampler", "SobolQMCNormalSampler", sample_shape=[16], seed=7),
            prune_baseline=False,
        ),
        references={"model": model},
    )
    assert type(acq) is qLogNoisyExpectedHypervolumeImprovement
    optimize = build_component(
        config("optimizer", "sobol", bounds=[[0.0], [1.0]], q=1, raw_samples=16, seed=7)
    )
    points, value = optimize(acq)
    assert points.shape == (1, 1)
    assert torch.isfinite(value).all()


def test_functional_variance_discovery():
    info = describe_component("acquisition", "FunctionalVarianceReduction")
    assert info["configuration_status"] == "supported"
    assert info["resolution_status"] == "resolved"


def test_optimizer_options_and_partitioning():
    from robotorchan.configuration import validate_config

    options = {"maxiter": 10}
    descriptor = config("optimizer", "botorch", options=options)
    assert validate_config(descriptor)["params"]["options"] == options
    partitioning = build_component(
        config(
            "partitioning",
            "FastNondominatedPartitioning",
            ref_point=[-0.1, -0.1],
            Y=[[0.0, 1.0], [1.0, 0.0]],
        )
    )
    assert partitioning.pareto_Y.shape == (2, 2)


def test_mixed_multitask_configuration():
    from robotorchan.models import MixedMultiTaskGP

    model = build_component(
        config(
            "model",
            "MixedMultiTaskGP",
            train_X=[[0.0, 0, 0], [0.5, 1, 0], [0.0, 0, 1], [0.5, 1, 1]],
            train_Y=[[0.0], [1.0], [0.2], [0.8]],
            task_feature=2,
            cat_dims=[1],
        )
    )
    assert type(model) is MixedMultiTaskGP


def test_reduced_gp_configuration():
    from robotorchan.models import PCAGP

    model = build_component(
        config(
            "model",
            "PCAGP",
            train_X=[[0.0, 0.2], [0.5, 0.4], [1.0, 0.8]],
            train_Y=[[0.0], [1.0], [0.0]],
            n_components=1,
        )
    )
    assert type(model) is PCAGP


def test_scalarized_posterior_configuration():
    from botorch.acquisition.objective import ScalarizedPosteriorTransform

    transform = build_component(
        config("posterior_transform", "ScalarizedPosteriorTransform", weights=[0.3, 0.7])
    )
    assert type(transform) is ScalarizedPosteriorTransform
    torch.testing.assert_close(transform.weights, torch.tensor([0.3, 0.7], dtype=torch.double))


def test_pairwise_configuration():
    from robotorchan.models import PairwiseGP

    model = build_component(
        config(
            "model",
            "PairwiseGP",
            datapoints=[[0.0], [0.5], [1.0]],
            comparisons=[[1, 0], [1, 2]],
        )
    )
    assert type(model) is PairwiseGP
