"""Standard factory discovery of temporal acquisition constructors."""

import subprocess
import sys
from dataclasses import FrozenInstanceError
from importlib import import_module
from pathlib import Path

import pytest
import torch
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition.factory import (
    create_acquisition,
    get_acquisition_builder,
    get_acquisition_builder_registry_entry,
    get_acquisition_class,
    get_acquisition_constructor,
    list_acquisition_builders,
    list_acquisitions,
)
from robotorchan.acquisition.temporal.information import (
    TemporalConditionalInformationGain,
    TemporalConditionalVarianceReduction,
)
from robotorchan.configuration import build_component
from robotorchan.models import (
    create_model,
    get_model_builder,
    get_model_class,
    get_model_constructor,
    list_model_builders,
    list_models,
)
from robotorchan.models.classification.binary.standard.single_task import (
    BinarySingleTaskGPClassifier,
)
from robotorchan.models.factory import get_model_builder_registry_entry
from robotorchan.models.temporal.combinatorial import TemporalBinaryGraphGP
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.models.temporal.multiobjective import make_dynamic_model_list
from robotorchan.models.temporal.state_space import StateSpaceMaternGP
from robotorchan.optim import (
    create_model_proposal,
    create_optimizer,
    list_model_proposals,
    list_optimizers,
)
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.dynamic_sampling import select_dynamic_thompson_candidates
from robotorchan.optim.factory import (
    get_model_proposal_registry_entry,
    get_temporal_optimizer_registry_entry,
    list_temporal_optimizers,
)
from robotorchan.workflow import ProblemSpec, SelectionStatus, check_compatibility, recommend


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
    factory = create_model("DynamicGP", X, Y, **kwargs).eval()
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


@pytest.mark.parametrize(
    "name",
    [
        "make_dynamic_acquisition",
        "make_forecast_logei",
        "make_temporal_logehvi",
        "make_forecast_logehvi",
        "make_temporal_classification_acquisition",
    ],
)
def test_acquisition_builder_registry_contract(name):
    entry = get_acquisition_builder_registry_entry(name)
    assert name in list_acquisition_builders()
    assert name not in list_acquisitions()
    assert entry.name == name
    assert entry.description and entry.limitations
    assert get_acquisition_builder(name) is getattr(import_module(entry.module), name)
    with pytest.raises(FrozenInstanceError):
        entry.name = "other"
    with pytest.raises(KeyError, match="Unknown acquisition"):
        get_acquisition_class(name)


@pytest.mark.parametrize("method", ["ucb", "ei"])
@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("maximize", [False, True])
def test_dynamic_acquisition_builder_numerical_equivalence(method, q, maximize):
    X = torch.tensor([[0.0, 0.2], [0.1, 0.5], [0.3, 0.8]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.new_tensor([[0.6, 0.2], [0.6, 0.7]])
    kwargs = dict(method=method, q=q, maximize=maximize)
    if method == "ei":
        kwargs["reference_X"] = reference
    name = "make_dynamic_acquisition"
    direct = get_acquisition_builder(name)(
        model, **kwargs, sampler=SobolQMCNormalSampler(torch.Size([16]), seed=42)
    )
    factory = create_acquisition(
        "DynamicAcquisition",
        model,
        **kwargs,
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=42),
    )
    candidates = X.new_tensor([[0.6, 0.3], [0.6, 0.8]])[:q].unsqueeze(0)
    assert type(factory) is type(direct)
    torch.testing.assert_close(factory(candidates), direct(candidates))


@pytest.mark.parametrize(
    "name", ["make_forecast_logei", "make_temporal_logehvi", "make_forecast_logehvi"]
)
@pytest.mark.parametrize("q", [1, 2])
def test_forecast_and_multiobjective_builder_equivalence(name, q):
    X = torch.tensor(
        [[0.0, 0.2, 0.0], [0.1, 0.5, 1.0], [0.3, 0.8, 0.0], [0.4, 0.1, 1.0]],
        dtype=torch.double,
    )
    reference = X.new_tensor([[0.6, 0.2, 0.0], [0.6, 0.7, 0.0]])
    scenarios = X.new_tensor([[0.0], [1.0]])
    kwargs = dict(mc_samples=16, seed=42)
    if name == "make_forecast_logei":
        model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.5).eval()
        args = (model, reference, (2,), scenarios)
        kwargs.update(q=q, weights=X.new_tensor([1.0, 2.0]))
    else:
        Y = torch.cat((X[:, 1:2], 1 - X[:, 1:2], X[:, 1:2] - 0.5), dim=-1)
        model = make_dynamic_model_list(X, Y, decision_time=0.5).eval()
        args = (model, reference, X.new_tensor([-1.0, -1.0]))
        kwargs.update(target_time=0.6, objective_indices=(0, 1), constraint_indices=(2,))
        if name == "make_forecast_logehvi":
            args += ((2,), scenarios)
            kwargs["weights"] = X.new_tensor([1.0, 2.0])
    direct = get_acquisition_builder(name)(*args, **kwargs)
    factory = create_acquisition(name, *args, **kwargs)
    candidates = reference[:q].unsqueeze(0)
    assert type(factory) is type(direct)
    torch.testing.assert_close(factory(candidates), direct(candidates))
    public_name = get_acquisition_builder_registry_entry(name).public_name
    params = {
        "model": {"$ref": "model"},
        "reference_X": reference.tolist(),
        "mc_samples": 16,
        "seed": 42,
    }
    if name == "make_forecast_logei":
        params["q"] = q
    else:
        params.update(
            ref_point=[-1.0, -1.0],
            target_time=0.6,
            objective_indices=[0, 1],
            constraint_indices=[2],
        )
    if name != "make_temporal_logehvi":
        params.update(
            context_indices=[2],
            scenarios={"$ref": "scenarios"},
            weights=[1.0, 2.0],
        )
    configured = build_component(
        {"version": 1, "kind": "acquisition", "type": public_name, "params": params},
        references={"model": model, "scenarios": scenarios},
    )
    assert type(configured) is type(direct)
    torch.testing.assert_close(configured(candidates), direct(candidates))
    if name != "make_temporal_logehvi":
        wrapper = build_component(
            {
                "version": 1,
                "kind": "acquisition",
                "type": "ForecastAwareAcquisition",
                "params": {
                    "acquisition": {"$ref": "base"},
                    "context_indices": [2],
                    "scenarios": scenarios.tolist(),
                    "weights": [1.0, 2.0],
                    "log_utility": True,
                    "scenario_acquisitions": [
                        {"$ref": "first"},
                        {"$ref": "second"},
                    ],
                },
            },
            references={
                "base": direct.acquisition,
                "first": direct.scenario_acquisitions[0],
                "second": direct.scenario_acquisitions[1],
            },
        )
        torch.testing.assert_close(wrapper(candidates), direct(candidates))


@pytest.mark.parametrize(
    "method", ["entropy", "margin", "bald", "probability_variance", "straddle"]
)
@pytest.mark.parametrize("q", [1, 2])
def test_classification_acquisition_builder_equivalence(method, q):
    X = torch.tensor([[0.0, 0.2], [0.1, 0.5], [0.3, 0.8]], dtype=torch.double)
    model = BinarySingleTaskGPClassifier(X, X.new_tensor([0, 1, 1])).eval()
    name = "make_temporal_classification_acquisition"
    kwargs = dict(method=method, q=q, num_samples=16)
    direct = get_acquisition_builder(name)(model, **kwargs)
    factory = create_acquisition(name, model, **kwargs)
    candidates = X.new_tensor([[0.6, 0.3], [0.6, 0.8]])[:q].unsqueeze(0)
    assert type(factory) is type(direct)
    torch.manual_seed(42)
    expected = direct(candidates)
    torch.manual_seed(42)
    torch.testing.assert_close(factory(candidates), expected)


def test_acquisition_builder_invalid_arguments_preserved():
    X = torch.tensor([[0.0, 0.2], [0.1, 0.5], [0.3, 0.8]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    with pytest.raises(KeyError, match="Unknown acquisition builder"):
        get_acquisition_builder("missing")
    with pytest.raises(ValueError, match="EI requires exactly one threshold"):
        create_acquisition("make_dynamic_acquisition", model, method="ei")
    with pytest.raises(ValueError, match="UCB does not use"):
        create_acquisition("make_dynamic_acquisition", model, best_f=0.5)


@pytest.mark.parametrize(
    "name,model,purpose",
    [
        ("TemporalDecoupledInformationGain", "ModelListGP", "active_learning"),
        ("TemporalDecoupledKnowledgeGradient", "ModelListGP", "bayesian_optimization"),
        ("TemporalHeterogeneousInformationGain", "HeterogeneousModel", "active_learning"),
        (
            "TemporalDecoupledParticleKnowledgeGradient",
            "HeterogeneousModel",
            "bayesian_optimization",
        ),
    ],
)
def test_temporal_masked_workflow_contract(name, model, purpose):
    spec = ProblemSpec(
        purpose=purpose,
        output_type="multi",
        decoupled=True,
        masked_pending=True,
        q=2,
        temporal=True,
    )
    result = check_compatibility(
        spec, model=model, acquisition=name, optimizer="optimize_temporal_decoupled"
    )
    assert result.status is SelectionStatus.CONDITIONAL, result.reasons
    assert any("derivative-free" in condition for condition in result.conditions)
    recommendations = recommend(spec, model=model, acquisition=name)
    assert len(recommendations) == 1
    assert recommendations[0].optimizer_name == "optimize_temporal_decoupled"
    assert "deadline" in recommendations[0].required_arguments()["acquisition"]
    for optimizer in ("botorch", "sobol", "optimize_acqf_decoupled"):
        result = check_compatibility(spec, model=model, acquisition=name, optimizer=optimizer)
        assert result.status is SelectionStatus.INCOMPATIBLE
    result = check_compatibility(
        spec, model="SingleTaskGP", acquisition=name, optimizer="optimize_temporal_decoupled"
    )
    assert result.status is SelectionStatus.INCOMPATIBLE


@pytest.mark.parametrize(
    "name,max_q",
    [
        ("optimize_acqf_at_time", None),
        ("optimize_temporal_alternating", 1),
        ("optimize_temporal_decoupled", None),
        ("optimize_temporal_discrete", None),
        ("optimize_temporal_hamming", 1),
        ("optimize_temporal_mixed_fidelity", None),
        ("optimize_temporal_output_fidelity", None),
        ("optimize_temporal_safe_acqf", None),
    ],
)
def test_temporal_optimizer_registry_contract(name, max_q):
    entry = get_temporal_optimizer_registry_entry(name)
    assert entry.name == name
    assert entry.max_q == max_q
    assert entry.input_contract and entry.output_contract and entry.limitations
    assert name in list_temporal_optimizers()
    assert name in list_optimizers()
    assert name not in list_model_proposals()
    configured = create_optimizer(name, decision_time=0.4)
    assert configured.func is getattr(import_module(entry.module), name)
    assert configured.keywords == {"decision_time": 0.4}
    with pytest.raises(FrozenInstanceError):
        entry.name = "other"


@pytest.mark.parametrize(
    "name", ["select_dynamic_thompson_candidates", "propose_dynamic_multi_region"]
)
def test_model_proposal_registry_contract(name):
    entry = get_model_proposal_registry_entry(name)
    assert entry.name == name
    assert entry.input_contract and entry.output_contract and entry.state_contract
    assert entry.limitations
    assert name in list_model_proposals()
    assert name not in list_optimizers()
    configured = create_model_proposal(name, decision_time=0.4)
    assert configured.func is getattr(import_module(entry.module), name)
    with pytest.raises(FrozenInstanceError):
        entry.name = "other"
    with pytest.raises(ValueError, match="Unknown optimizer"):
        create_optimizer(name)


def test_temporal_search_factory_unknown_names():
    with pytest.raises(KeyError):
        get_temporal_optimizer_registry_entry("unknown")
    with pytest.raises(KeyError):
        get_model_proposal_registry_entry("unknown")
    with pytest.raises(ValueError, match="Unknown model proposal"):
        create_model_proposal("unknown")
    with pytest.raises(TypeError):
        create_model_proposal("select_dynamic_thompson_candidates", nonexistent=True)


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("maximize", [True, False])
def test_dynamic_thompson_factory_equivalence(q, maximize):
    x = torch.tensor([[0.0, 0.2], [0.1, 0.8], [0.3, 0.4]], dtype=torch.double)
    model = make_dynamic_gp(x, x[:, 1:2], decision_time=0.4).eval()
    choices = x.new_tensor([[0.6, 0.1], [0.6, 0.3], [0.6, 0.7], [0.6, 0.9]])
    choices = torch.cat((choices, choices[-1:]))
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1]), x.new_tensor([1.0]), 0.25),)
    )
    kwargs = dict(
        decision_time=0.4,
        target_time=0.6,
        q=q,
        maximize=maximize,
        constraints=constraints,
    )
    propose = create_model_proposal("select_dynamic_thompson_candidates", **kwargs)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        direct = select_dynamic_thompson_candidates(model, choices, **kwargs)
        torch.manual_seed(42)
        selected = propose(model, choices)
    torch.testing.assert_close(selected, direct)
    assert selected.shape == (q, 2)
    assert len(torch.unique(selected, dim=0)) == q
    assert torch.all(selected[:, 0] == 0.6)
    assert torch.all(selected[:, 1] >= 0.25)
    invalid = choices.clone()
    invalid[0, 0] = 0.5
    with pytest.raises(ValueError, match="requested target time"):
        propose(model, invalid)


@pytest.mark.parametrize(
    "optimizer", ["optimize_temporal_mixed_fidelity", "optimize_temporal_output_fidelity"]
)
@pytest.mark.parametrize("multi_fidelity", [True, False])
def test_temporal_fidelity_optimizer_compatibility(optimizer, multi_fidelity):
    spec = ProblemSpec(
        purpose="active_learning",
        output_type="multi",
        decoupled=True,
        masked_pending=True,
        multi_fidelity=multi_fidelity,
        temporal=True,
        candidate_constrained=True,
        q=2,
    )
    result = check_compatibility(
        spec,
        model="ModelListGP",
        acquisition="TemporalDecoupledInformationGain",
        optimizer=optimizer,
    )
    if multi_fidelity:
        assert result.status is SelectionStatus.CONDITIONAL, result.reasons
        assert any("derivative-free" in condition for condition in result.conditions)
        if optimizer == "optimize_temporal_output_fidelity":
            assert any("no interpoint constraints" in item for item in result.conditions)
    else:
        assert result.status is SelectionStatus.INCOMPATIBLE
        assert any("multi-fidelity" in reason for reason in result.reasons)


@pytest.mark.parametrize(
    "optimizer", ["optimize_temporal_mixed_fidelity", "optimize_temporal_output_fidelity"]
)
def test_temporal_fidelity_optimizer_rejects_scalar_workflow(optimizer):
    spec = ProblemSpec(purpose="bayesian_optimization", multi_fidelity=True, temporal=True)
    result = check_compatibility(
        spec,
        model="SingleTaskGP",
        acquisition="qLogExpectedImprovement",
        optimizer=optimizer,
    )
    assert result.status is SelectionStatus.INCOMPATIBLE
    assert any("decoupled evaluations" in reason for reason in result.reasons)


@pytest.mark.parametrize("optimizer", ["botorch", "sobol", "optimize_acqf_botorch"])
def test_temporal_workflow_rejects_unfixed_time_optimizer(optimizer):
    spec = ProblemSpec(purpose="bayesian_optimization", temporal=True)
    result = check_compatibility(
        spec, model="SingleTaskGP", acquisition="LogExpectedImprovement", optimizer=optimizer
    )
    assert result.status is SelectionStatus.INCOMPATIBLE
    assert any("fixes evaluation time" in reason for reason in result.reasons)


def test_temporal_workflow_accepts_static_acquisition_with_fixed_time():
    spec = ProblemSpec(purpose="bayesian_optimization", temporal=True)
    result = check_compatibility(
        spec,
        model="SingleTaskGP",
        acquisition="LogExpectedImprovement",
        optimizer="optimize_acqf_at_time",
    )
    assert result.status is SelectionStatus.CONDITIONAL, result.reasons


@pytest.mark.parametrize("temporal,decoupled", [(False, True), (True, False)])
def test_deadline_requires_temporal_decoupled_contract(temporal, decoupled):
    with pytest.raises(ValueError, match="deadline_aware requires"):
        ProblemSpec(
            purpose="active_learning",
            output_type="multi",
            temporal=temporal,
            decoupled=decoupled,
            deadline_aware=True,
        )


def test_deadline_aware_multifidelity_recommendation():
    spec = ProblemSpec(
        purpose="active_learning",
        output_type="multi",
        temporal=True,
        decoupled=True,
        deadline_aware=True,
        multi_fidelity=True,
    )
    result = recommend(
        spec,
        acquisition="TemporalDecoupledInformationGain",
        optimizer="optimize_temporal_output_fidelity",
    )
    assert any(item.model_name == "ModelListGP" for item in result)
    rejected = check_compatibility(
        spec,
        model="ModelListGP",
        acquisition="qPosteriorVariance",
        optimizer="optimize_temporal_output_fidelity",
    )
    assert rejected.status is SelectionStatus.INCOMPATIBLE
    assert any("deadline-aware" in reason for reason in rejected.reasons)


@pytest.mark.parametrize(
    "granularity,optimizer",
    [
        ("batch", "optimize_temporal_decoupled"),
        ("candidate", "optimize_temporal_mixed_fidelity"),
        ("output", "optimize_temporal_output_fidelity"),
    ],
)
def test_temporal_fidelity_granularity_selects_optimizer(granularity, optimizer):
    spec = ProblemSpec(
        purpose="active_learning",
        temporal=True,
        output_type="multi",
        decoupled=True,
        multi_fidelity=True,
        fidelity_granularity=granularity,
    )
    name = "TemporalDecoupledInformationGain"
    results = recommend(spec, model="ModelListGP", acquisition=name)
    assert len(results) == 1
    assert results[0].optimizer_name == optimizer
    for other in (
        "optimize_temporal_decoupled",
        "optimize_temporal_mixed_fidelity",
        "optimize_temporal_output_fidelity",
    ):
        if other != optimizer:
            result = check_compatibility(
                spec, model="ModelListGP", acquisition=name, optimizer=other
            )
            assert result.status is SelectionStatus.INCOMPATIBLE


def test_forecast_context_requires_scenario_utility():
    spec = ProblemSpec(purpose="bayesian_optimization", temporal=True, forecast_context=True)
    result = check_compatibility(
        spec,
        model="SingleTaskGP",
        acquisition="LogExpectedImprovement",
        optimizer="optimize_acqf_at_time",
    )
    assert result.status is SelectionStatus.INCOMPATIBLE
    results = recommend(spec, model="SingleTaskGP")
    assert len(results) == 1
    assert results[0].acquisition_name == "ForecastAwareAcquisition"
    assert results[0].compatibility.status is SelectionStatus.CONDITIONAL


def test_temporal_specific_problem_requirements():
    with pytest.raises(ValueError, match="forecast_context requires"):
        ProblemSpec(purpose="active_learning", forecast_context=True)
    with pytest.raises(ValueError, match="fidelity_granularity requires"):
        ProblemSpec(purpose="active_learning", temporal=True, fidelity_granularity="output")
    with pytest.raises(ValueError, match="invalid fidelity_granularity"):
        ProblemSpec(purpose="active_learning", fidelity_granularity="invalid")


def test_explicit_temporal_builders_use_existing_recommendation():
    spec = ProblemSpec(purpose="bayesian_optimization", temporal=True)
    results = recommend(spec, model="make_dynamic_gp", acquisition="make_dynamic_acquisition")
    assert len(results) == 1
    result = results[0]
    assert result.compatibility.status is SelectionStatus.CONDITIONAL
    assert "decision_time" in result.required_arguments()["model"]
    assert "model" in result.required_arguments()["acquisition"]
    assert result.optimizer_name == "optimize_acqf_at_time"


@pytest.mark.parametrize("kind", ["binary", "multiclass", "ordinal"])
def test_classification_builder_requires_matching_observation_kind(kind):
    from robotorchan.workflow.components import evaluate_component_inventory

    spec = ProblemSpec(purpose="active_learning", temporal=True, observation_kind=kind)
    result = evaluate_component_inventory(
        spec,
        models=("make_dynamic_gp",),
        acquisitions=("make_temporal_classification_acquisition", "make_dynamic_acquisition"),
        optimizers=(),
        search_strategies=(),
    )
    assert result.models[0].status is SelectionStatus.INCOMPATIBLE
    assert result.acquisitions[0].status is SelectionStatus.CONDITIONAL
    assert result.acquisitions[1].status is SelectionStatus.INCOMPATIBLE


def test_temporal_decoupled_builder_matches_masked_acquisition():
    spec = ProblemSpec(
        purpose="active_learning", temporal=True, output_type="multi", decoupled=True
    )
    results = recommend(
        spec,
        model="make_temporal_decoupled_model",
        acquisition="TemporalDecoupledInformationGain",
    )
    assert len(results) == 1
    assert results[0].compatibility.status is SelectionStatus.CONDITIONAL


def test_static_problem_rejects_temporal_builders():
    spec = ProblemSpec(purpose="bayesian_optimization")
    result = check_compatibility(
        spec, model="make_dynamic_gp", acquisition="make_dynamic_acquisition"
    )
    assert result.status is SelectionStatus.INCOMPATIBLE


def test_all_factory_constructors_are_discoverable_without_changing_class_lists():
    assert set(list_models(include_builders=True)) == set(list_models()) | set(
        list_model_builders(canonical=True)
    )
    assert set(list_acquisitions(include_builders=True)) == set(list_acquisitions()) | set(
        list_acquisition_builders(canonical=True)
    )
    assert not set(list_models()) & set(list_model_builders(canonical=True))
    assert not set(list_acquisitions()) & set(list_acquisition_builders(canonical=True))
    for name in list_models():
        assert get_model_constructor(name) is get_model_class(name)
    for name in list_model_builders():
        entry = get_model_builder_registry_entry(name)
        assert entry.public_name in list_model_builders(canonical=True)
        assert get_model_constructor(name) is get_model_builder(name)
        assert get_model_constructor(entry.public_name) is get_model_builder(name)
        assert get_model_builder_registry_entry(entry.public_name) is entry
    for name in list_acquisitions():
        assert get_acquisition_constructor(name) is get_acquisition_class(name)
    for name in list_acquisition_builders():
        entry = get_acquisition_builder_registry_entry(name)
        assert entry.public_name in list_acquisition_builders(canonical=True)
        assert get_acquisition_constructor(name) is get_acquisition_builder(name)
        assert get_acquisition_constructor(entry.public_name) is get_acquisition_builder(name)
        assert get_acquisition_builder_registry_entry(entry.public_name) is entry


@pytest.mark.parametrize(
    "spec",
    [
        ProblemSpec(purpose="bayesian_optimization"),
        ProblemSpec(purpose="bayesian_optimization", temporal=True, input_type="mixed"),
        ProblemSpec(purpose="active_learning", temporal=True, observation_kind="binary"),
        ProblemSpec(purpose="active_learning", temporal=True, output_type="multi", decoupled=True),
        ProblemSpec(purpose="bayesian_optimization", temporal=True, forecast_context=True),
    ],
)
def test_all_builder_aliases_have_identical_component_contracts(spec):
    from robotorchan.workflow.components import evaluate_component_inventory

    model_names = list_model_builders()
    acquisition_names = list_acquisition_builders()
    canonical_models = tuple(
        get_model_builder_registry_entry(name).public_name for name in model_names
    )
    canonical_acquisitions = tuple(
        get_acquisition_builder_registry_entry(name).public_name for name in acquisition_names
    )
    assert len(set(canonical_models)) == len(model_names)
    assert len(set(canonical_acquisitions)) == len(acquisition_names)
    legacy = evaluate_component_inventory(
        spec,
        models=model_names,
        acquisitions=acquisition_names,
        optimizers=(),
        search_strategies=(),
    )
    canonical = evaluate_component_inventory(
        spec,
        models=canonical_models,
        acquisitions=canonical_acquisitions,
        optimizers=(),
        search_strategies=(),
    )
    for left, right in zip(
        (*legacy.models, *legacy.acquisitions),
        (*canonical.models, *canonical.acquisitions),
        strict=True,
    ):
        assert left.status == right.status
        assert left.reasons == right.reasons


@pytest.mark.parametrize(
    "name,options",
    [
        ("TemporalBinaryGraphFromHistory", {"decision_time": 0.5}),
        ("TemporalSVGP", {"num_inducing": 2}),
        ("TemporalMultioutputSVGP", {"num_inducing": 2}),
        ("TemporalLocalGP", {"center": 0.3, "size": 3}),
        ("TemporalWeightedGP", {"as_of": 0.5, "half_life": 0.2}),
    ],
)
def test_configured_temporal_model_builders(name, options):
    X = torch.tensor([[0.0, 0.0], [0.1, 1.0], [0.3, 0.0], [0.4, 1.0]], dtype=torch.double)
    Y = X[:, :1]
    if name == "TemporalMultioutputSVGP":
        Y = torch.cat((Y, 1 - Y), dim=-1)
    params = {"train_X": X.tolist(), "train_Y": {"$ref": "Y"}, **options}
    kwargs = dict(options)
    if name == "TemporalWeightedGP":
        noise = torch.full_like(Y, 0.01)
        params["train_Yvar"] = noise.tolist()
        kwargs["train_Yvar"] = noise
    torch.manual_seed(42)
    direct = get_model_constructor(name)(X, Y, **kwargs).eval()
    torch.manual_seed(42)
    configured = build_component(
        {"version": 1, "kind": "model", "type": name, "params": params},
        references={"Y": Y},
    ).eval()
    query = X.new_tensor([[0.6, 0.0], [0.7, 1.0]])
    assert type(configured) is type(direct)
    # Variational parameters can initialize on the first posterior call.
    # Match the RNG instead of loading exact-GP training state into an SVGP.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        expected = direct.posterior(query)
        torch.manual_seed(43)
        actual = configured.posterior(query)
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.variance, expected.variance)
