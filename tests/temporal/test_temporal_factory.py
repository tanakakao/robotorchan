"""Standard factory discovery of temporal acquisition constructors."""

import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import torch

from robotorchan.acquisition.factory import (
    create_acquisition,
    get_acquisition_class,
    list_acquisitions,
)
from robotorchan.acquisition.temporal_active import (
    TemporalConditionalInformationGain,
    TemporalConditionalVarianceReduction,
)
from robotorchan.models import (
    create_model,
    get_model_builder,
    get_model_class,
    list_model_builders,
    list_models,
)
from robotorchan.models.factory import get_model_builder_registry_entry
from robotorchan.models.temporal.combinatorial import TemporalBinaryGraphGP
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.models.temporal.state_space import StateSpaceMaternGP


@pytest.mark.parametrize(
    "name",
    [
        "ForecastAwareAcquisition",
        "TemporalIntegratedVarianceReduction",
        "TemporalInformationGain",
        "TemporalUncertainty",
        "TemporalLevelSetReduction",
        "TemporalConditionalVarianceReduction",
        "TemporalConditionalInformationGain",
        "TemporalConditionalLevelSetReduction",
        "TemporalClassificationInformationGain",
        "TemporalCostAwareAcquisition",
        "TemporalDecoupledInformationGain",
        "TemporalDecoupledKnowledgeGradient",
        "TemporalHeterogeneousInformationGain",
        "TemporalDecoupledParticleKnowledgeGradient",
        "TemporalRobustAcquisition",
        "TemporalBinaryRobustAcquisition",
        "TemporalCategoricalRobustAcquisition",
    ],
)
def test_temporal_acquisition_discovery(name):
    assert name in list_acquisitions()
    assert get_acquisition_class(name).__name__ == name
    assert "_TemporalMaskedAcquisition" not in list_acquisitions()


@pytest.mark.parametrize(
    "constructor", [TemporalConditionalVarianceReduction, TemporalConditionalInformationGain]
)
def test_temporal_factory_preserves_conditional_information(constructor):
    X = torch.tensor([[0.0, 0.2], [0.1, 0.5], [0.3, 0.8]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.new_tensor([[0.8, 0.2], [0.9, 0.7]])
    pending = X.new_tensor([[0.5, 0.4]])
    kwargs = dict(observation_variance=0.01, X_pending=pending)
    direct = constructor(model, reference, **kwargs)
    factory = create_acquisition(constructor.__name__, model, reference, **kwargs)
    assert type(factory) is constructor
    assert factory.model is model
    for q in (1, 2):
        points = X.new_tensor([[0.6, 0.3], [0.6, 0.8]])[:q]
        torch.testing.assert_close(factory(points), direct(points))


@pytest.mark.parametrize(
    "name",
    [
        "CensoredSingleTaskGP",
        "ColoredNoiseStateSpaceGP",
        "GPStateSpaceModel",
        "LongFormatMultiOutputGP",
        "MultiOutputColoredNoiseStateSpaceGP",
        "MultiOutputStateSpaceMaternGP",
        "ScenarioMomentGP",
        "StateSpaceMaternGP",
        "StreamingVariationalGP",
        "TemporalBinaryGraphGP",
    ],
)
def test_temporal_model_class_discovery(name):
    assert name in list_models()
    assert get_model_class(name).__name__ == name
    assert "WeightedVariationalELBO" not in list_models()


def test_state_space_factory_preserves_posterior():
    X = torch.tensor([[0.0], [0.2], [0.4]], dtype=torch.double)
    Y = X.sin()
    kwargs = dict(lengthscale=0.3, outputscale=1.0, noise_variance=0.01, mean=0.0)
    direct = StateSpaceMaternGP(X, Y, **kwargs).eval()
    factory = create_model("StateSpaceMaternGP", X, Y, **kwargs).eval()
    assert type(factory) is StateSpaceMaternGP
    query = X.new_tensor([[0.5], [0.7]])
    torch.testing.assert_close(factory.posterior(query).mean, direct.posterior(query).mean)
    torch.testing.assert_close(factory.posterior(query).variance, direct.posterior(query).variance)


def test_binary_graph_factory_preserves_posterior():
    X = torch.tensor([[0.0, 0], [0.2, 1], [0.4, 0]], dtype=torch.double)
    Y = X[:, 1:2]
    direct = TemporalBinaryGraphGP(X, Y).eval()
    factory = create_model("TemporalBinaryGraphGP", X, Y).eval()
    factory.load_state_dict(direct.state_dict())
    assert type(factory) is TemporalBinaryGraphGP
    query = X.new_tensor([[0.5, 0], [0.7, 1]])
    torch.testing.assert_close(factory.posterior(query).mean, direct.posterior(query).mean)
    torch.testing.assert_close(factory.posterior(query).variance, direct.posterior(query).variance)


@pytest.mark.parametrize(
    "name",
    [
        "make_dynamic_gp",
        "make_dynamic_model_list",
        "make_temporal_decoupled_model",
        "make_temporal_heterogeneous_model",
        "make_temporal_binary_graph_gp",
        "make_temporal_ski_gp",
        "make_temporal_svgp",
        "make_temporal_multioutput_svgp",
        "make_temporal_local_gp",
        "make_temporal_weighted_gp",
        "make_multioutput_streaming_gp",
    ],
)
def test_temporal_builder_discovery(name):
    assert name in list_model_builders()
    assert get_model_builder(name).__name__ == name
    assert name not in list_models()
    with pytest.raises(KeyError, match="Unknown model"):
        get_model_class(name)


@pytest.mark.parametrize("mixed", [False, True])
def test_dynamic_builder_filters_arrivals_before_model_construction(mixed):
    X = torch.tensor(
        [[0.0, 0.2, 0], [0.1, 0.5, 1], [0.3, 0.8, 0], [0.4, 0.9, 1]],
        dtype=torch.double,
    )
    Y = X.new_tensor([[0.1], [0.4], [1000], [2000]])
    arrivals = X.new_tensor([0.0, 0.2, 0.8, 0.9])
    kwargs = dict(
        decision_time=0.5,
        available_times=arrivals,
        cat_dims=[2] if mixed else None,
    )
    direct = make_dynamic_gp(X, Y, **kwargs).eval()
    factory = create_model("make_dynamic_gp", X, Y, **kwargs).eval()
    assert type(factory) is type(direct)
    torch.testing.assert_close(factory.raw_train_X, X[:2])
    torch.testing.assert_close(factory.raw_train_Y, Y[:2])
    factory.load_state_dict(direct.state_dict())
    query = X.new_tensor([[0.6, 0.3, 0], [0.6, 0.7, 1]])
    torch.testing.assert_close(factory.posterior(query).mean, direct.posterior(query).mean)
    torch.testing.assert_close(factory.posterior(query).variance, direct.posterior(query).variance)


def test_unknown_builder_rejected_and_class_resolution_unchanged():
    with pytest.raises(KeyError, match="Unknown model builder"):
        get_model_builder("not_a_builder")
    assert get_model_class("TemporalBinaryGraphGP") is TemporalBinaryGraphGP
    assert get_model_builder("make_dynamic_gp") is make_dynamic_gp


@pytest.mark.parametrize("name", list_model_builders())
def test_temporal_builder_registry_contract(name):
    entry = get_model_builder_registry_entry(name)
    builder = get_model_builder(name)
    assert entry.name == name
    assert entry.module == builder.__module__
    assert entry.input_contract and entry.output_contract and entry.history_contract
    assert entry.limitations
    root = Path(__file__).resolve().parents[2]
    docs = entry.documentation
    for path in (docs.guide, docs.theory, docs.notebook):
        assert (root / path).is_file()
    with pytest.raises(FrozenInstanceError):
        entry.name = "other"


def test_builder_registry_distinguishes_arrival_and_caller_filtering():
    dynamic = get_model_builder_registry_entry("make_dynamic_gp")
    sparse = get_model_builder_registry_entry("make_temporal_svgp")
    heterogeneous = get_model_builder_registry_entry("make_temporal_heterogeneous_model")
    assert dynamic.history_contract == "filtered by decision time"
    assert sparse.history_contract == "caller-filtered"
    assert heterogeneous.history_contract == "output-specific resolved history"
    with pytest.raises(KeyError):
        get_model_builder_registry_entry("unknown")


@pytest.mark.parametrize("first_module", ["robotorchan.optim", "robotorchan.workflow"])
def test_temporal_optimizer_factory_import_order(first_module):
    script = f"""
from importlib import import_module
import_module({first_module!r})
from robotorchan.optim import create_optimizer, list_optimizers
from robotorchan.optim.temporal_decoupled import optimize_temporal_decoupled
assert "optimize_temporal_decoupled" in list_optimizers()
configured = create_optimizer("optimize_temporal_decoupled", decision_time=0.5)
assert configured.func is optimize_temporal_decoupled
assert configured.keywords == {{"decision_time": 0.5}}
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)
