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


def test_nonstationary_configuration():
    from robotorchan.models import NonstationarySingleTaskGP

    model = build_component(
        config(
            "model",
            "NonstationarySingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
            lengthscale_floor=0.01,
        )
    )
    assert type(model) is NonstationarySingleTaskGP


def test_deep_gp_configuration():
    from robotorchan.models import SingleTaskDeepGP

    model = build_component(
        config(
            "model",
            "SingleTaskDeepGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
            hidden_dims=[2],
            num_inducing=3,
            posterior_samples=8,
        )
    )
    assert type(model) is SingleTaskDeepGP


def test_nonlinear_constraints_reference_contract():
    from robotorchan.configuration import ConfigurationError, validate_config

    def boundary(x):
        return x[0] - 0.2

    descriptor = config(
        "constraint",
        "CandidateConstraints",
        nonlinear_inequality_constraints=[
            {"function": {"$ref": "boundary"}, "is_intrapoint": True}
        ],
    )
    constraints = build_component(descriptor, references={"boundary": boundary})
    assert constraints.nonlinear_inequality_constraints == ((boundary, True),)
    with pytest.raises(ConfigurationError, match="missing runtime reference"):
        build_component(descriptor)
    descriptor["params"]["nonlinear_inequality_constraints"][0]["is_intrapoint"] = 1
    with pytest.raises(ConfigurationError, match="boolean"):
        validate_config(descriptor)


def test_output_constraints_configuration():
    from botorch.acquisition.logei import qLogExpectedImprovement

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
        )
    )
    model.eval()

    def outcome_constraint(samples):
        return samples[..., 0] - 0.8

    descriptor = config(
        "acquisition",
        "qLogExpectedImprovement",
        model={"$ref": "model"},
        best_f=0.0,
        constraints=[{"$ref": "limit"}],
    )
    acq = build_component(descriptor, references={"model": model, "limit": outcome_constraint})
    assert isinstance(acq, qLogExpectedImprovement)
    assert torch.isfinite(acq(torch.tensor([[[0.4]]], dtype=torch.double))).all()


def test_state_space_configuration():
    from robotorchan.models.temporal import StateSpaceMaternGP

    model = build_component(
        config(
            "model",
            "StateSpaceMaternGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
            nu=1.5,
        )
    )
    assert type(model) is StateSpaceMaternGP


def test_uncertain_input_configuration():
    from robotorchan.models import UncertainInputSingleTaskGP

    model = build_component(
        config(
            "model",
            "UncertainInputSingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
            train_X_std=[[0.01], [0.01], [0.01]],
        )
    )
    assert type(model) is UncertainInputSingleTaskGP


def test_turbo_configuration():
    from robotorchan.optim.trust_region.turbo import TuRBOStrategy

    strategy = build_component(
        config(
            "search_strategy",
            "TuRBOStrategy",
            bounds=[[0.0], [1.0]],
            center=[0.5],
            state=config("state", "TuRBOState", dim=1, batch_size=1),
        )
    )
    assert type(strategy) is TuRBOStrategy


def test_structural_causal_configuration():
    from robotorchan.causal.scm import StructuralCausalModel

    descriptor = config(
        "causal_model",
        "StructuralCausalModel",
        graph=config("causal_graph", "CausalGraph", parents={"x": [], "y": ["x"]}),
        equations={"x": {"$ref": "source"}, "y": {"$ref": "response"}},
    )
    scm = build_component(
        descriptor, references={"source": lambda _: 2.0, "response": lambda p: p["x"] * 3.0}
    )
    assert type(scm) is StructuralCausalModel
    assert scm.evaluate() == {"x": 2.0, "y": 6.0}


def test_multi_region_state_configuration():
    state = build_component(
        config(
            "multi_region_state",
            "TuRBOMultiRegionState",
            bounds=[[0.0], [1.0]],
            centers=[[0.2], [0.8]],
        )
    )
    assert state.n_trust_regions == 2


def test_contextual_optimizer_configuration():
    from robotorchan.optim.contextual import ContextualOptimizer

    factory = build_component(
        config(
            "optimizer",
            "ContextualOptimizer",
            bounds=[[0.0, 0.0], [1.0, 1.0]],
            decision_indices=[0],
            context_indices=[1],
        )
    )
    assert type(factory()) is ContextualOptimizer


def test_configuration_coverage():
    from robotorchan.discovery import configuration_coverage

    for kind in ("model", "acquisition", "optimizer", "search_strategy", "model_proposal"):
        report = configuration_coverage(kind)
        categories = (
            "direct",
            "alias_only",
            "unverified",
            "import_unavailable",
            "base_class_only",
        )
        identifiers = [name for key in categories for name in report[key]]
        assert report["total_identifiers"] == len(identifiers)
        assert len(identifiers) == len(set(identifiers))
        assert set(identifiers) == set(list_components(kind))
        assert report["direct_count"] == len(report["direct"])
        assert report["base_class_only"] == (
            ["SklearnBinaryClassifier", "SklearnMulticlassClassifier"] if kind == "model" else []
        )
        assert not report["configuration_only"]
        assert 0 <= report["direct_fraction"] <= 1
        json.dumps(report, allow_nan=False)


def test_configured_tree_classifier():
    pytest.importorskip("sklearn")
    model = build_component(
        config(
            "model",
            "RandomForestBinaryClassifier",
            train_X=[[0.0], [0.2], [0.8], [1.0]],
            train_Y=[0, 0, 1, 1],
            n_estimators=8,
            random_state=7,
        )
    )
    model.fit()
    from robotorchan.models.factory import get_model_constructor

    native = get_model_constructor("RandomForestBinaryClassifier")(
        train_X=torch.tensor([[0.0], [0.2], [0.8], [1.0]], dtype=torch.double),
        train_Y=torch.tensor([0, 0, 1, 1], dtype=torch.long),
        n_estimators=8,
        random_state=7,
    )
    native.fit()
    query = torch.tensor([[0.1], [0.5], [0.9]], dtype=torch.double)
    probabilities = model.predict_proba(query)
    assert probabilities.shape == (3, 2)
    torch.testing.assert_close(probabilities.sum(dim=-1), probabilities.new_ones(3))
    torch.testing.assert_close(probabilities, native.predict_proba(query))


def test_discrete_trust_region_configuration():
    from robotorchan.optim.trust_region.discrete import DiscreteTrustRegionStrategy

    strategy = build_component(
        config(
            "search_strategy",
            "DiscreteTrustRegionStrategy",
            space=config(
                "variable_space",
                "MixedVariableSpace",
                bounds=[[0.0, 0.0], [1.0, 1.0]],
                integer_dims=[0, 1],
            ),
            center=[0.0, 0.0],
            state=config("discrete_state", "DiscreteTrustRegionState", max_radius=2),
        )
    )
    assert type(strategy) is DiscreteTrustRegionStrategy
    assert strategy.state.max_radius == 2


def test_multifidelity_knowledge_gradient_configuration():
    from botorch.acquisition.knowledge_gradient import qMultiFidelityKnowledgeGradient

    model = build_component(
        config(
            "model",
            "SingleTaskMultiFidelityGP",
            train_X=[[0.0, 0.5], [1.0, 0.5], [0.0, 1.0], [1.0, 1.0]],
            train_Y=[[0.1], [0.9], [0.0], [1.0]],
            data_fidelities=[1],
        )
    )

    def project(X):
        projected = X.clone()
        projected[..., 1] = 1.0
        return projected

    acq = build_component(
        config(
            "acquisition",
            "qMultiFidelityKnowledgeGradient",
            model={"$ref": "model"},
            num_fantasies=2,
            current_value={"$ref": "current"},
            project={"$ref": "project"},
            cost_aware_utility=config(
                "cost_utility",
                "InverseCostWeightedUtility",
                cost_model=config(
                    "cost_model",
                    "AffineFidelityCostModel",
                    fidelity_weights={"1": 1.0},
                    fixed_cost=0.1,
                ),
            ),
        ),
        references={
            "model": model,
            "project": project,
            "current": torch.tensor(0.5, dtype=torch.double),
        },
    )
    assert type(acq) is qMultiFidelityKnowledgeGradient
    assert acq.get_augmented_q_batch_size(q=1) == 3


def test_multistep_configuration():
    from botorch.acquisition.multi_step_lookahead import qMultiStepLookahead

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
        )
    )
    acq = build_component(
        config(
            "acquisition",
            "qMultiStepLookahead",
            model={"$ref": "model"},
            batch_sizes=[1, 1],
            samplers=[
                config("sampler", "SobolQMCNormalSampler", sample_shape=[2], seed=7),
                config("sampler", "SobolQMCNormalSampler", sample_shape=[2], seed=8),
            ],
        ),
        references={"model": model},
    )
    assert type(acq) is qMultiStepLookahead
    X = torch.full((1, acq.get_augmented_q_batch_size(q=1), 1), 0.4, dtype=torch.double)
    assert torch.isfinite(acq(X)).all()


def test_all_search_strategies_have_configuration_contracts():
    assert set(list_configurable_components("search_strategy")) == set(
        list_components("search_strategy")
    )


def test_embedding_and_baxus_configuration():
    from robotorchan.optim.embedding.baxus import BAxUSStrategy
    from robotorchan.optim.embedding.rembo import REMBOStrategy

    bounds = [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]
    rembo = build_component(
        config("search_strategy", "REMBOStrategy", bounds=bounds, embedding_dim=2, seed=7)
    )
    assert type(rembo) is REMBOStrategy
    baxus = build_component(
        config(
            "search_strategy",
            "BAxUSStrategy",
            bounds=bounds,
            state=config("baxus_state", "BAxUSState", dim=4, eval_budget=32),
            seed=7,
        )
    )
    assert type(baxus) is BAxUSStrategy


def test_mixed_search_strategy_configuration():
    from robotorchan.optim.strategies.mixed import MixedSpaceStrategy

    strategy = build_component(
        config(
            "search_strategy",
            "MixedSpaceStrategy",
            bounds=[[0.0, 0.0], [1.0, 1.0]],
            fixed_features_list=[{"1": 0.0}, {"1": 1.0}],
        )
    )
    assert type(strategy) is MixedSpaceStrategy
    assert strategy.fixed_features_list == [{1: 0.0}, {1: 1.0}]


@pytest.mark.parametrize("kind", ["optimizer", "model_proposal"])
def test_complete_optimizer_configuration_inventory(kind):
    assert set(list_configurable_components(kind)) == set(list_components(kind))


def test_direct_sampling_optimizer_configuration():
    from robotorchan.optim.backends.sampling import optimize_acqf_sampling

    optimizer = build_component(
        config(
            "optimizer",
            "optimize_acqf_sampling",
            bounds=[[0.0], [1.0]],
            q=1,
            num_samples=16,
            method="sobol",
            seed=7,
        )
    )
    assert optimizer.func is optimize_acqf_sampling
    assert optimizer.keywords["num_samples"] == 16


def test_dynamic_region_state_configuration():
    from robotorchan.optim.trust_region.dynamic_multi import DynamicMultiRegionState

    state = build_component(
        config(
            "dynamic_region_state",
            "DynamicMultiRegionState",
            regions=[
                config("state", "TuRBOState", dim=1, batch_size=1),
                config("state", "TuRBOState", dim=1, batch_size=1),
            ],
            restart_lengths=[0.8, 0.8],
        )
    )
    assert type(state) is DynamicMultiRegionState
    assert isinstance(state.regions, tuple)
    assert state.restart_lengths == (0.8, 0.8)


def test_configured_heteroskedastic_multifidelity():
    from robotorchan.models.factory import get_model_constructor

    name = "HeteroskedasticMultiFidelityGP"
    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0, 0.5], [1.0, 0.5], [0.0, 1.0], [1.0, 1.0]],
            train_Y=[[0.1], [0.9], [0.0], [1.0]],
            data_fidelities=[1],
        )
    )
    assert type(model) is get_model_constructor(name)


def test_configured_contaminated_gp():
    from robotorchan.models.factory import get_model_constructor

    name = "ContaminatedSingleTaskGP"
    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
            num_inducing=3,
            contamination_probability=0.1,
        )
    )
    assert type(model) is get_model_constructor(name)


def test_configured_mixed_pca_gp():
    from robotorchan.models import MixedPCAGP

    model = build_component(
        config(
            "model",
            "MixedPCAGP",
            train_X=[[0.0, 0.1, 0], [0.3, 0.4, 1], [0.7, 0.6, 0], [1.0, 0.9, 1]],
            train_Y=[[0.0], [0.4], [0.7], [1.0]],
            n_components=1,
            cat_dims=[2],
        )
    )
    assert type(model) is MixedPCAGP


def test_configured_pca_multitask_gp():
    from robotorchan.models import PCAMultiTaskGP

    model = build_component(
        config(
            "model",
            "PCAMultiTaskGP",
            train_X=[[0.0, 0.1, 0], [1.0, 0.9, 0], [0.0, 0.1, 1], [1.0, 0.9, 1]],
            train_Y=[[0.0], [1.0], [0.2], [0.8]],
            task_feature=2,
            n_components=1,
        )
    )
    assert type(model) is PCAMultiTaskGP


def test_configured_multifidelity_multiclass_gp():
    from robotorchan.models.factory import get_model_constructor

    name = "MultiFidelityMulticlassGPClassifier"
    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0, 0.5], [0.5, 0.5], [1.0, 1.0]],
            train_Y=[0, 1, 2],
            num_classes=3,
            data_fidelities=[1],
            inducing_points=3,
        )
    )
    assert type(model) is get_model_constructor(name)


def test_configured_map_saas_binary_gp():
    from robotorchan.models.factory import get_model_constructor

    name = "MapSaasBinarySingleTaskGPClassifier"
    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0, 0.1], [0.5, 0.4], [1.0, 0.9]],
            train_Y=[0, 1, 1],
            tau=0.1,
        )
    )
    assert type(model) is get_model_constructor(name)


def test_fully_bayesian_configuration_contract():
    schema = configuration_schema("model", "MixedSaasFullyBayesianMultiTaskGP")
    params = schema["properties"]["params"]
    assert {"train_X", "train_Y", "task_feature", "cat_dims"} <= set(params["required"])
    assert "use_input_warping" not in params["properties"]


def test_configured_multioutput_state_space():
    from robotorchan.models.temporal.multivariate_state import MultiOutputStateSpaceMaternGP

    model = build_component(
        config(
            "model",
            "MultiOutputStateSpaceMaternGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]],
            nus=[1.5, 0.5],
        )
    )
    assert type(model) is MultiOutputStateSpaceMaternGP
    assert model.num_outputs == 2


def test_configured_censored_gp():
    from robotorchan.models.temporal.censored import CensoredSingleTaskGP

    model = build_component(
        config(
            "model",
            "CensoredSingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            lower=[[0.0], [0.4], [0.9]],
            upper=[[0.1], [0.6], [1.0]],
            noise_scale=0.1,
            num_inducing=3,
        )
    )
    assert type(model) is CensoredSingleTaskGP


def test_structured_model_contracts():
    from robotorchan.configuration import ConfigurationError, validate_config

    descriptor = config(
        "model",
        "HierarchicalConditionalKernelGP",
        train_X=[[0.0, 0.2, 0.0], [1.0, 0.0, 0.7]],
        train_Y=[[0.1], [0.8]],
        hierarchical_dependencies={"0": {"0": [1], "1": [2]}},
    )
    assert validate_config(descriptor) == descriptor
    descriptor["params"]["hierarchical_dependencies"]["0"]["0.0"] = [1]
    with pytest.raises(ConfigurationError):
        validate_config(descriptor)


def test_heterogeneous_model_configuration_schema():
    from robotorchan.configuration import ConfigurationError, validate_config

    descriptor = config(
        "model",
        "HeterogeneousMTGP",
        train_Xs=[[[0.1, 0.2], [0.3, 0.4]], [[0.1], [0.5], [0.9]]],
        train_Ys=[[[1.0], [1.5]], [[0.8], [1.2], [1.8]]],
        train_Yvars=None,
        feature_indices=[[0, 1], [0]],
        full_feature_dim=2,
    )
    assert validate_config(descriptor) == descriptor
    descriptor["params"]["feature_indices"] = [[0, -1], [0]]
    with pytest.raises(ConfigurationError):
        validate_config(descriptor)


def test_configured_physical_anisotropic_kernel():
    from robotorchan.physics.anisotropic import PhysicalAnisotropicKernel

    def local_factor(X):
        return torch.eye(X.shape[-1], dtype=X.dtype, device=X.device).expand(
            *X.shape[:-1], X.shape[-1], X.shape[-1]
        )

    kernel = build_component(
        config("kernel", "PhysicalAnisotropicKernel", local_factor={"$ref": "factor"}),
        references={"factor": local_factor},
    )
    assert type(kernel) is PhysicalAnisotropicKernel


def test_configured_bocs():
    from robotorchan.models.standard.bocs import BOCSSurrogate

    model = build_component(
        config(
            "model",
            "BOCSSurrogate",
            train_X=[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
            train_Y=[[0.0], [1.0], [0.5], [0.2]],
        )
    )
    assert type(model) is BOCSSurrogate


@pytest.mark.parametrize(
    "name,params",
    [
        ("LabelNoiseBinarySingleTaskGPClassifier", {"flip_probability": 0.05}),
        ("ContaminatedBinarySingleTaskGPClassifier", {"contamination_probability": 0.1}),
    ],
)
def test_configured_robust_binary_classifier(name, params):
    from robotorchan.models.factory import get_model_constructor

    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0], [0.4], [0.6], [1.0]],
            train_Y=[0, 0, 1, 1],
            inducing_points=3,
            **params,
        )
    )
    assert type(model) is get_model_constructor(name)


def test_configured_label_noise_ordinal():
    from robotorchan.models.factory import get_model_constructor

    name = "LabelNoiseOrdinalGPClassifier"
    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[0, 1, 2],
            num_classes=3,
            transition_matrix=[[0.9, 0.1, 0.0], [0.05, 0.9, 0.05], [0.0, 0.1, 0.9]],
        )
    )
    assert type(model) is get_model_constructor(name)


@pytest.mark.parametrize(
    "name,extra",
    [
        ("PCABinarySingleTaskGPClassifier", {"n_components": 1}),
        ("MixedBinarySingleTaskGPClassifier", {"cat_dims": [1]}),
        ("ContinuousUncertainInputBinarySingleTaskGPClassifier", {}),
        (
            "UncertainCategoricalBinarySingleTaskGPClassifier",
            {"cat_dims": [1], "uncertain_cat_dim": 1},
        ),
    ],
)
def test_configured_specialized_binary_classifier(name, extra):
    from robotorchan.models.factory import get_model_constructor

    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0, 0.0], [0.3, 1.0], [0.7, 0.0], [1.0, 1.0]],
            train_Y=[0, 0, 1, 1],
            **extra,
        )
    )
    assert type(model) is get_model_constructor(name)


def test_configured_multitask_ordinal_classifier():
    from robotorchan.models.factory import get_model_constructor

    name = "MultiTaskOrdinalGPClassifier"
    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0, 0], [0.5, 0], [1.0, 0], [0.0, 1], [0.5, 1], [1.0, 1]],
            train_Y=[0, 1, 2, 0, 1, 2],
            num_classes=3,
            task_feature=1,
        )
    )
    assert type(model) is get_model_constructor(name)


@pytest.mark.parametrize(
    "name,extra",
    [
        ("InfiniteWidthBNNGP", {"depth": 2}),
        ("MixedInfiniteWidthBNNGP", {"cat_dims": [1]}),
        ("MixedSpectralMixtureGP", {"cat_dims": [1], "num_mixtures": 2}),
    ],
)
def test_configured_expressive_regression(name, extra):
    from robotorchan.models.factory import get_model_constructor

    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0, 0.0], [0.3, 1.0], [0.7, 0.0], [1.0, 1.0]],
            train_Y=[[0.0], [0.3], [0.7], [1.0]],
            **extra,
        )
    )
    assert type(model) is get_model_constructor(name)


@pytest.mark.parametrize(
    "name,extra",
    [
        ("InfiniteWidthBNNBinaryGPClassifier", {"depth": 2}),
        ("MixedSpectralMixtureBinaryGPClassifier", {"cat_dims": [1], "num_mixtures": 2}),
    ],
)
def test_configured_expressive_binary(name, extra):
    from robotorchan.models.factory import get_model_constructor

    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0, 0.0], [0.3, 1.0], [0.7, 0.0], [1.0, 1.0]],
            train_Y=[0, 0, 1, 1],
            **extra,
        )
    )
    assert type(model) is get_model_constructor(name)


@pytest.mark.parametrize(
    "name",
    [
        "ExpectedPredictiveInformationGain",
        "qExpectedPredictiveInformationGain",
        "qJointExpectedPredictiveInformationGain",
        "qConditionalExpectedPredictiveInformationGain",
    ],
)
@pytest.mark.parametrize("use_reference", [False, True])
def test_configured_predictive_information_gain(name, use_reference):
    from robotorchan.acquisition.factory import get_acquisition_constructor

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
        )
    )
    model.eval()
    target = [[0.2], [0.8]]
    acq = build_component(
        config(
            "acquisition",
            name,
            model={"$ref": "model"},
            target_X={"$ref": "target"} if use_reference else target,
            observation_noise=0.01,
            target_weights=[0.5, 0.5],
        ),
        references={"model": model, "target": torch.tensor(target, dtype=torch.double)},
    )
    assert type(acq) is get_acquisition_constructor(name)
    assert torch.isfinite(acq(torch.tensor([[[0.4]]], dtype=torch.double))).all()


@pytest.mark.parametrize("name", ["TemporalRobustAcquisition", "TemporalBinaryRobustAcquisition"])
@pytest.mark.parametrize("use_reference", [False, True])
def test_configured_temporal_robust_acquisition(name, use_reference):
    from robotorchan.acquisition.factory import get_acquisition_constructor
    from robotorchan.objectives.risk import Expectation

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]],
            train_Y=[[0.0], [1.0], [0.0]],
        )
    )
    model.eval()
    base = build_component(
        config("acquisition", "qPosteriorVariance", model={"$ref": "model"}),
        references={"model": model},
    )
    binary = name == "TemporalBinaryRobustAcquisition"
    key = "flip_masks" if binary else "offsets"
    values = [[False], [True]] if binary else [[0.0], [0.1]]
    tensor = torch.tensor(values, dtype=torch.bool if binary else torch.double)
    acq = build_component(
        config(
            "acquisition",
            name,
            acquisition={"$ref": "base"},
            dimensions=[1],
            risk={"$ref": "risk"},
            **{key: {"$ref": "scenarios"} if use_reference else values},
        ),
        references={"base": base, "risk": Expectation(), "scenarios": tensor},
    )
    assert type(acq) is get_acquisition_constructor(name)
    assert acq.dimensions == (1,)
    X = torch.tensor([[[0.4, 0.0]]], dtype=torch.double)
    expected = torch.stack([base(z) for z in acq.scenario_inputs(X)]).mean(dim=0)
    torch.testing.assert_close(acq(X), expected)


def test_configured_temporal_cost_acquisition():
    from robotorchan.acquisition.temporal.cost import TemporalCostAwareAcquisition

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
        )
    )
    model.eval()
    base = build_component(
        config("acquisition", "qPosteriorVariance", model={"$ref": "model"}),
        references={"model": model},
    )

    def cost(X):
        return torch.full_like(X[..., 0], 2.0)

    acq = build_component(
        config(
            "acquisition",
            "TemporalCostAwareAcquisition",
            acquisition={"$ref": "base"},
            cost={"$ref": "cost"},
        ),
        references={"base": base, "cost": cost},
    )
    assert type(acq) is TemporalCostAwareAcquisition
    X = torch.tensor([[[0.4]]], dtype=torch.double)
    torch.testing.assert_close(acq(X), base(X) / 2)


@pytest.mark.parametrize(
    "name",
    [
        "TemporalIntegratedVarianceReduction",
        "TemporalInformationGain",
        "TemporalUncertainty",
        "TemporalLevelSetReduction",
        "TemporalConditionalVarianceReduction",
        "TemporalConditionalInformationGain",
        "TemporalConditionalLevelSetReduction",
    ],
)
@pytest.mark.parametrize("use_reference", [False, True])
def test_configured_temporal_gaussian_information(name, use_reference):
    from robotorchan.acquisition.factory import get_acquisition_constructor

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
        )
    )
    model.eval()
    target = [[0.2], [0.8]]
    params = {"model": {"$ref": "model"}, "observation_variance": 0.01}
    if name != "TemporalUncertainty":
        params["reference_X"] = {"$ref": "target"} if use_reference else target
        if "InformationGain" in name:
            params["reference_jitter"] = 1e-5
        else:
            params["weights"] = [0.5, 0.5]
    if "LevelSet" in name:
        params["threshold"] = 0.5
    if "Conditional" in name:
        params["X_pending"] = [[0.6]]
    acq = build_component(
        config("acquisition", name, **params),
        references={"model": model, "target": torch.tensor(target, dtype=torch.double)},
    )
    assert type(acq) is get_acquisition_constructor(name)
    value = acq(torch.tensor([[[0.4]]], dtype=torch.double))
    assert torch.isfinite(value).all()
    assert (value >= 0).all()


@pytest.mark.parametrize("use_reference", [False, True])
def test_configured_temporal_categorical_robust(use_reference):
    from robotorchan.acquisition.temporal.robust import TemporalCategoricalRobustAcquisition

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]],
            train_Y=[[0.0], [1.0], [0.0]],
        )
    )
    model.eval()
    base = build_component(
        config("acquisition", "qPosteriorVariance", model={"$ref": "model"}),
        references={"model": model},
    )
    levels = [0.0, 1.0]
    transitions = [[0.0, 1.0], [1.0, 0.0]]
    acq = build_component(
        config(
            "acquisition",
            "TemporalCategoricalRobustAcquisition",
            acquisition={"$ref": "base"},
            levels={"1": {"$ref": "levels"} if use_reference else levels},
            transitions={"1": {"$ref": "transitions"} if use_reference else transitions},
        ),
        references={
            "base": base,
            "levels": torch.tensor(levels, dtype=torch.double),
            "transitions": torch.tensor(transitions, dtype=torch.double),
        },
    )
    assert type(acq) is TemporalCategoricalRobustAcquisition
    X = torch.tensor([[[0.4, 0.0]]], dtype=torch.double)
    scenarios = acq.scenario_inputs(X)
    assert scenarios[1][0, 0, 1] == 1
    expected = torch.stack([base(z) for z in scenarios]).amin(dim=0)
    torch.testing.assert_close(acq(X), expected)


@pytest.mark.parametrize(
    "name,parameter",
    [
        ("TemporalDecoupledInformationGain", "information"),
        ("TemporalDecoupledKnowledgeGradient", "knowledge_gradient"),
        ("TemporalDecoupledParticleKnowledgeGradient", "knowledge_gradient"),
        ("TemporalHeterogeneousInformationGain", "model"),
    ],
)
def test_temporal_decoupled_rejects_wrong_native_reference(name, parameter):
    from robotorchan.configuration import ConfigurationError

    params = {
        parameter: {"$ref": "invalid"},
        "history": {"$ref": "history"},
        "decision_time": 0.0,
        "deadline": 1.0,
        "arrival": {"$ref": "arrival"},
    }
    if name == "TemporalDecoupledKnowledgeGradient":
        params["pending_sampler"] = {"$ref": "sampler"}
    if name == "TemporalHeterogeneousInformationGain":
        params.update(
            reference_X=[[0.5]],
            X_evaluation_mask=[[True, True]],
            output_weights=[0.5, 0.5],
            observation_variances=[0.01, None],
        )
    with pytest.raises(ConfigurationError, match="runtime reference must be"):
        build_component(config("acquisition", name, **params), references={"invalid": object()})


@pytest.mark.parametrize(
    "name,extra,q",
    [
        ("LogProbabilityOfImprovement", {"best_f": 0.5}, 1),
        ("qAnalyticProbabilityOfImprovement", {"best_f": 0.5}, 2),
        ("PosteriorStandardDeviation", {}, 1),
        ("qLowerConfidenceBound", {"beta": 0.2}, 2),
        ("qProbabilityOfImprovement", {"best_f": 0.5, "tau": 0.01}, 2),
        ("qPosteriorStandardDeviation", {}, 2),
    ],
)
def test_configured_native_probability_and_uncertainty_acquisitions(name, extra, q):
    from robotorchan.acquisition.factory import get_acquisition_constructor

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [0.5], [1.0]],
        )
    )
    model.eval()
    descriptor = config("acquisition", name, model={"$ref": "gp"}, **extra)
    constructor = get_acquisition_constructor(name)
    torch.manual_seed(17)
    acq = build_component(json.loads(json.dumps(descriptor)), references={"gp": model})
    torch.manual_seed(17)
    native = constructor(model=model, **extra)
    assert type(acq) is type(native)
    X = torch.linspace(0.2, 0.8, q, dtype=torch.double).reshape(1, q, 1)
    torch.manual_seed(23)
    actual = acq(X)
    torch.manual_seed(23)
    expected = native(X)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "name",
    [
        "LogConstrainedExpectedImprovement",
        "ConstrainedExpectedImprovement",
        "LogProbabilityOfFeasibility",
    ],
)
def test_configured_analytic_outcome_constraints(name):
    from robotorchan.acquisition.factory import get_acquisition_constructor

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]],
        )
    )
    model.eval()
    extra = {} if name == "LogProbabilityOfFeasibility" else {"best_f": 0.5, "objective_index": 0}
    acq = build_component(
        config("acquisition", name, model={"$ref": "gp"}, constraints={"1": [None, 0.8]}, **extra),
        references={"gp": model},
    )
    assert type(acq) is get_acquisition_constructor(name)
    assert torch.isfinite(acq(torch.tensor([[[0.5]]], dtype=torch.double))).all()


def test_configured_multi_output_objective():
    from botorch.acquisition.multi_objective.objective import WeightedMCMultiOutputObjective

    objective = build_component(
        config("multi_output_objective", "WeightedMCMultiOutputObjective", weights=[1.0, -1.0])
    )
    assert type(objective) is WeightedMCMultiOutputObjective
    samples = torch.tensor([[[1.0, 2.0]]], dtype=torch.double)
    assert torch.equal(objective(samples), samples * torch.tensor([1.0, -1.0]))


def test_invalid_outcome_bounds():
    from robotorchan.configuration import ConfigurationError, validate_config

    descriptor = config(
        "acquisition",
        "LogProbabilityOfFeasibility",
        model={"$ref": "gp"},
        constraints={"1": [0.8, 0.2]},
    )
    with pytest.raises(ConfigurationError):
        validate_config(descriptor)


@pytest.mark.parametrize(
    "name,extra",
    [
        ("qMaxValueEntropy", {"candidate_set": [[0.1], [0.4], [0.9]], "num_mv_samples": 4}),
        (
            "qLowerBoundMaxValueEntropy",
            {"candidate_set": [[0.1], [0.4], [0.9]], "num_mv_samples": 4},
        ),
        ("qNegIntegratedPosteriorVariance", {"mc_points": [[0.1], [0.4], [0.9]]}),
    ],
)
def test_configured_information_acquisitions(name, extra):
    from robotorchan.acquisition.factory import get_acquisition_constructor

    torch.manual_seed(7)
    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [0.5], [1.0]],
        )
    )
    model.eval()
    acq = build_component(
        config("acquisition", name, model={"$ref": "gp"}, **extra),
        references={"gp": model},
    )
    assert type(acq) is get_acquisition_constructor(name)
    assert torch.isfinite(acq(torch.tensor([[[0.3]]], dtype=torch.double))).all()


def test_configured_preference_qeubo():
    from botorch.acquisition.preference import qExpectedUtilityOfBestOption

    model = build_component(
        config(
            "model",
            "PairwiseGP",
            datapoints=[[0.0], [0.5], [1.0]],
            comparisons=[[2, 1], [1, 0], [2, 0]],
        )
    )
    model.eval()
    acq = build_component(
        config(
            "acquisition",
            "qExpectedUtilityOfBestOption",
            pref_model={"$ref": "pref"},
            sampler=config("sampler", "SobolQMCNormalSampler", sample_shape=[16], seed=7),
        ),
        references={"pref": model},
    )
    assert type(acq) is qExpectedUtilityOfBestOption
    assert torch.isfinite(acq(torch.tensor([[[0.2], [0.8]]], dtype=torch.double))).all()


@pytest.mark.parametrize("name", ["NoisyExpectedImprovement", "LogNoisyExpectedImprovement"])
def test_configured_analytic_noisy_improvement(name):
    from robotorchan.acquisition.factory import get_acquisition_constructor

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [0.5], [1.0]],
            train_Yvar=[[0.01], [0.01], [0.01]],
        )
    )
    model.eval()
    acq = build_component(
        config(
            "acquisition",
            name,
            model={"$ref": "gp"},
            X_observed=[[0.0], [0.5], [1.0]],
            num_fantasies=4,
        ),
        references={"gp": model},
    )
    assert type(acq) is get_acquisition_constructor(name)
    assert torch.isfinite(acq(torch.tensor([[[0.3]]], dtype=torch.double))).all()


def test_configured_log_probability_of_feasibility():
    from botorch.acquisition.logei import qLogProbabilityOfFeasibility

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [0.5], [1.0]],
        )
    )
    model.eval()
    acq = build_component(
        config(
            "acquisition",
            "qLogProbabilityOfFeasibility",
            model={"$ref": "gp"},
            constraints=[{"$ref": "constraint"}],
            sampler=config("sampler", "SobolQMCNormalSampler", sample_shape=[16], seed=7),
        ),
        references={"gp": model, "constraint": lambda samples: samples[..., 0] - 0.5},
    )
    assert type(acq) is qLogProbabilityOfFeasibility
    assert torch.isfinite(acq(torch.tensor([[[0.3]]], dtype=torch.double))).all()


def test_configured_hypervolume_knowledge_gradient():
    from botorch.acquisition.multi_objective.hypervolume_knowledge_gradient import (
        qHypervolumeKnowledgeGradient,
    )
    from botorch.models.model_list_gp_regression import ModelListGP

    from robotorchan.configuration import ConfigurationError

    models = [
        build_component(
            config(
                "model",
                "SingleTaskGP",
                train_X=[[0.0], [0.5], [1.0]],
                train_Y=outcomes,
            )
        )
        for outcomes in ([[0.0], [0.5], [1.0]], [[1.0], [0.5], [0.0]])
    ]
    model = ModelListGP(*models)
    model.eval()
    acq = build_component(
        config(
            "acquisition",
            "qHypervolumeKnowledgeGradient",
            model={"$ref": "gp"},
            ref_point=[-0.1, -0.1],
            num_fantasies=2,
            num_pareto=2,
        ),
        references={"gp": model},
    )
    assert type(acq) is qHypervolumeKnowledgeGradient
    assert acq.get_augmented_q_batch_size(1) == 5

    with pytest.raises(ConfigurationError, match="ModelList"):
        build_component(
            config(
                "acquisition",
                "qHypervolumeKnowledgeGradient",
                model={"$ref": "gp"},
                ref_point=[-0.1, -0.1],
                num_fantasies=2,
                num_pareto=2,
            ),
            references={"gp": models[0]},
        )


@pytest.mark.parametrize(
    "name,extra",
    [
        ("ContextualBinaryGPClassifier", {"context_feature": 2}),
        ("HierarchicalBinaryGPClassifier", {"group_feature": 1, "subgroup_feature": 2}),
        ("ContextualMulticlassGPClassifier", {"context_feature": 2, "num_classes": 3}),
        (
            "HierarchicalOrdinalGPClassifier",
            {"group_feature": 1, "subgroup_feature": 2, "num_classes": 3},
        ),
    ],
)
def test_configured_contextual_and_hierarchical_classifiers(name, extra):
    from robotorchan.models.factory import get_model_constructor

    labels = [0, 1, 0, 1, 0, 1] if "Binary" in name else [0, 1, 2, 0, 1, 2]
    model = build_component(
        config(
            "model",
            name,
            train_X=[
                [0.0, 0, 0],
                [0.5, 0, 0],
                [1.0, 0, 1],
                [0.0, 0, 1],
                [0.5, 1, 2],
                [1.0, 1, 2],
            ],
            train_Y=labels,
            **extra,
        )
    )
    assert type(model) is get_model_constructor(name)


@pytest.mark.parametrize(
    "name", ["PCAMultiFidelityGP", "PLSMultiFidelityGP", "RandomProjectionMultiFidelityGP"]
)
def test_configured_reduced_multifidelity_gp(name):
    from robotorchan.models.factory import get_model_constructor

    model = build_component(
        config(
            "model",
            name,
            train_X=[
                [0.0, 0.2, 0.5],
                [0.3, 0.1, 1.0],
                [0.7, 0.8, 0.5],
                [1.0, 0.5, 1.0],
            ],
            train_Y=[[0.1], [0.3], [0.8], [1.0]],
            n_components=1,
            data_fidelities=[2],
        )
    )
    assert type(model) is get_model_constructor(name)
    assert model.fidelity_dims == (2,)
    assert model.reduced_design_dim == 1


def test_configured_mixed_pairwise_gp():
    from robotorchan.models.factory import get_model_constructor

    model = build_component(
        config(
            "model",
            "MixedPairwiseGP",
            datapoints=[[0.0, 0], [0.5, 1], [1.0, 0]],
            comparisons=[[2, 1], [1, 0], [2, 0]],
            cat_dims=[1],
        )
    )
    assert type(model) is get_model_constructor("MixedPairwiseGP")


def test_configured_mixed_variational_gp():
    from robotorchan.models.factory import get_model_constructor

    model = build_component(
        config(
            "model",
            "MixedSingleTaskVariationalGP",
            train_X=[[0.0, 0], [0.5, 1], [1.0, 0]],
            train_Y=[[0.0], [0.5], [1.0]],
            cat_dims=[1],
            inducing_points=2,
        )
    )
    assert type(model) is get_model_constructor("MixedSingleTaskVariationalGP")


@pytest.mark.parametrize(
    "name,extra",
    [
        ("NonstationaryMulticlassGPClassifier", {}),
        ("NonstationaryOrdinalGPClassifier", {}),
        ("MixedNonstationaryMulticlassGPClassifier", {"cat_dims": [1]}),
        ("MixedNonstationaryOrdinalGPClassifier", {"cat_dims": [1]}),
        ("JointEncoderMulticlassGPClassifier", {"latent_dim": 1}),
        ("JointEncoderOrdinalGPClassifier", {"latent_dim": 1}),
    ],
)
def test_configured_expressive_categorical_classifiers(name, extra):
    from robotorchan.models.factory import get_model_constructor

    model = build_component(
        config(
            "model",
            name,
            train_X=[[0.0, 0], [0.2, 1], [0.4, 0], [0.6, 1], [0.8, 0], [1.0, 1]],
            train_Y=[0, 1, 2, 0, 1, 2],
            num_classes=3,
            **extra,
        )
    )
    assert type(model) is get_model_constructor(name)


def test_configured_model_composition():
    from robotorchan.models.factory import get_model_constructor

    regression = config(
        "model",
        "SingleTaskGP",
        train_X=[[0.0], [0.5], [1.0]],
        train_Y=[[0.0], [0.5], [1.0]],
    )
    binary = config(
        "model",
        "BinarySingleTaskGPClassifier",
        train_X=[[0.0], [0.5], [1.0]],
        train_Y=[0, 0, 1],
    )
    model_list = build_component(config("model", "ModelListGP", models=[regression, regression]))
    assert type(model_list) is get_model_constructor("ModelListGP")
    assert len(model_list.models) == 2
    assert model_list.models[0] is not model_list.models[1]

    classifier = build_component(binary)
    heterogeneous = build_component(
        config(
            "model",
            "HeterogeneousModel",
            models=[regression, {"$ref": "classifier"}],
            names=["response", "label"],
        ),
        references={"classifier": classifier},
    )
    assert type(heterogeneous) is get_model_constructor("HeterogeneousModel")
    assert heterogeneous.models[1] is classifier

    classification_list = build_component(
        config("model", "ClassificationModelList", models=[binary, binary])
    )
    assert type(classification_list) is get_model_constructor("ClassificationModelList")
    assert len(classification_list.models) == 2


@pytest.mark.parametrize(
    "name,extra",
    [
        ("GPBinaryClassificationEnsemble", {}),
        ("HeterogeneousBinaryClassificationEnsemble", {"weights": [1.0, 2.0]}),
        ("MulticlassClassificationEnsemble", {"weights": [1.0, 2.0]}),
        ("OrdinalClassificationEnsemble", {"weights": [1.0, 2.0]}),
    ],
)
def test_configured_classification_ensemble(name, extra):
    from robotorchan.models.factory import get_model_constructor

    if "Binary" in name:
        classifier = "BinarySingleTaskGPClassifier"
        labels = [0, 0, 1]
        classes = {}
    else:
        classifier = (
            "OrdinalSingleTaskGPClassifier"
            if name.startswith("Ordinal")
            else "MulticlassSingleTaskGPClassifier"
        )
        labels = [0, 1, 2]
        classes = {"num_classes": 3}
    member = config(
        "model",
        classifier,
        train_X=[[0.0], [0.5], [1.0]],
        train_Y=labels,
        **classes,
    )
    model = build_component(config("model", name, members=[member, member], **extra))
    assert type(model) is get_model_constructor(name)
    assert len(model.members) == 2


@pytest.mark.parametrize(
    "name",
    [
        "BootstrapGradientBoostingBinaryClassifier",
        "BootstrapMulticlassClassificationEnsemble",
        "BootstrapGradientBoostingMulticlassClassifier",
        "BootstrapGradientBoostingOrdinalClassifier",
    ],
)
def test_configured_bootstrap_classifier(name):
    from robotorchan.models.factory import get_model_constructor

    binary = "Binary" in name
    params = {
        "train_X": [[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]],
        "train_Y": [0, 1, 0, 1, 0, 1] if binary else [0, 1, 2, 0, 1, 2],
        "n_members": 2,
        "random_state": 17,
    }
    if not binary:
        params["num_classes"] = 3
    descriptor = config("model", name, **params)
    model = build_component(json.loads(json.dumps(descriptor)))
    constructor = get_model_constructor(name)
    assert type(model) is constructor

    native_params = dict(params)
    native_params["train_X"] = torch.tensor(params["train_X"], dtype=torch.double)
    native_params["train_Y"] = torch.tensor(params["train_Y"], dtype=torch.long)
    native = constructor(**native_params)
    model.fit()
    native.fit()

    query = torch.tensor([[0.1], [0.45], [0.9]], dtype=torch.double)
    actual = model.predict_proba(query)
    expected = native.predict_proba(query)
    assert actual.shape == (3, 2 if binary else 3)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.sum(dim=-1), actual.new_ones(3))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        model.probability_variance(query), native.probability_variance(query)
    )
    torch.testing.assert_close(model.mutual_information(query), native.mutual_information(query))


def test_configured_dynamic_model_list():
    from robotorchan.models.factory import get_model_constructor

    X = [[0.0, 0.0], [0.2, 0.5], [0.4, 1.0], [0.8, 0.5]]
    Y = [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [0.8, 0.2]]
    options = {"decision_time": 0.5, "available_times": [0.0, 0.2, 0.6, 0.8]}
    configured = build_component(
        config("model", "DynamicModelList", train_X=X, train_Y=Y, **options)
    ).eval()
    native = get_model_constructor("DynamicModelList")(
        torch.tensor(X, dtype=torch.double),
        torch.tensor(Y, dtype=torch.double),
        decision_time=0.5,
        available_times=torch.tensor(options["available_times"], dtype=torch.double),
    ).eval()
    assert len(configured.models) == 2
    query = torch.tensor([[0.5, 0.2], [0.6, 0.8]], dtype=torch.double)
    actual = configured.posterior(query)
    expected = native.posterior(query)
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.variance, expected.variance)


def test_configured_reduced_binary_gp():
    from robotorchan.models.factory import get_model_constructor

    descriptor = config(
        "model",
        "ReducedBinarySingleTaskGPClassifier",
        train_X=[[0.0, 0.1], [0.2, 0.3], [0.8, 0.7], [1.0, 0.9]],
        train_Y=[0, 0, 1, 1],
        input_reducer=config("input_reducer", "PCAInputReducer", n_components=1),
    )
    model = build_component(json.loads(json.dumps(descriptor)))
    assert type(model) is get_model_constructor("ReducedBinarySingleTaskGPClassifier")
    assert model.original_input_dim == 2
    assert model.reduced_input_dim == 1


def test_configured_streaming_conversion_requires_model_list():
    from robotorchan.configuration import ConfigurationError

    model = build_component(
        config("model", "SingleTaskGP", train_X=[[0.0], [1.0]], train_Y=[[0.0], [1.0]])
    )
    with pytest.raises(ConfigurationError, match="ModelList"):
        build_component(
            config("model", "MultioutputStreamingFromFittedGPs", model={"$ref": "model"}),
            references={"model": model},
        )


def test_configured_structural_causal_model():
    from robotorchan.causal.intervention import HardIntervention
    from robotorchan.causal.scm import StructuralCausalModel

    graph = config("causal_graph", "CausalGraph", parents={"x": [], "y": ["x"]})
    descriptor = config(
        "model",
        "StructuralCausalModel",
        graph=graph,
        equations={"x": {"$ref": "root"}, "y": {"$ref": "effect"}},
    )
    model = build_component(
        json.loads(json.dumps(descriptor)),
        references={"root": lambda parents: 1.0, "effect": lambda parents: 2 * parents["x"]},
    )
    assert type(model) is StructuralCausalModel
    assert model.evaluate() == {"x": 1.0, "y": 2.0}
    assert model.evaluate(HardIntervention({"x": 3.0})) == {"x": 3.0, "y": 6.0}


def test_configured_causal_gp_models():
    from robotorchan.causal.data import CausalObservation
    from robotorchan.causal.gp_scm import GPStructuralCausalModel
    from robotorchan.causal.graph import CausalGraph
    from robotorchan.causal.intervention import HardIntervention
    from robotorchan.causal.surrogate import InterventionGPSurrogate
    from robotorchan.configuration import ConfigurationError

    graph = CausalGraph({"x": [], "y": ["x"]})
    records = [
        CausalObservation({"x": x, "y": 2 * x}, HardIntervention({"x": x})) for x in (0.0, 0.5, 1.0)
    ]
    refs = {"graph": graph, **{f"obs{i}": record for i, record in enumerate(records)}}
    observations = [{"$ref": f"obs{i}"} for i in range(len(records))]
    params = {"graph": {"$ref": "graph"}, "observations": observations}
    scm = build_component(config("model", "GPStructuralCausalModel", **params), references=refs)
    assert type(scm) is GPStructuralCausalModel
    assert scm.graph is graph
    assert scm.observations == tuple(records)
    descriptor = config(
        "model", "InterventionGPSurrogate", outcome="y", intervention_nodes=["x"], **params
    )
    configured = build_component(descriptor, references=refs)
    native = InterventionGPSurrogate(graph, "y", ["x"], records)
    assert type(configured) is type(native)
    torch.testing.assert_close(configured.train_X, native.train_X)
    torch.testing.assert_close(configured.train_Y, native.train_Y)
    configured.model.eval()
    native.model.eval()
    query = torch.tensor([[0.25], [0.75]], dtype=torch.double)
    torch.testing.assert_close(configured.posterior(query).mean, native.posterior(query).mean)
    torch.testing.assert_close(
        configured.posterior(query).variance, native.posterior(query).variance
    )
    with pytest.raises(ConfigurationError, match="CausalObservation"):
        build_component(descriptor, references={**refs, "obs0": graph})


def test_configured_scalarized_posterior_mean():
    from botorch.acquisition.analytic import ScalarizedPosteriorMean

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [0.5], [1.0]],
        )
    ).eval()
    descriptor = config(
        "acquisition", "ScalarizedPosteriorMean", model={"$ref": "gp"}, weights=[0.25, 0.75]
    )
    configured = build_component(json.loads(json.dumps(descriptor)), references={"gp": model})
    weights = torch.tensor([0.25, 0.75], dtype=torch.double)
    native = ScalarizedPosteriorMean(model, weights)
    query = torch.tensor([[[0.2], [0.8]], [[0.3], [0.6]]], dtype=torch.double)
    assert type(configured) is type(native)
    torch.testing.assert_close(configured(query), native(query))
    assert torch.isfinite(configured(query)).all()


def test_configured_projected_acquisition():
    from botorch.acquisition.analytic import PosteriorMean
    from botorch.acquisition.knowledge_gradient import ProjectedAcquisitionFunction

    from robotorchan.configuration import ConfigurationError

    model = build_component(
        config(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [0.5], [1.0]],
        )
    ).eval()

    def project(X):
        return X.clamp(max=0.5)

    descriptor = config(
        "acquisition",
        "ProjectedAcquisitionFunction",
        base_value_function=config("acquisition", "PosteriorMean", model={"$ref": "gp"}),
        project={"$ref": "project"},
    )
    configured = build_component(
        json.loads(json.dumps(descriptor)), references={"gp": model, "project": project}
    )
    native = ProjectedAcquisitionFunction(PosteriorMean(model), project)
    query = torch.tensor([[[0.2]], [[0.8]]], dtype=torch.double)
    assert type(configured) is type(native)
    torch.testing.assert_close(configured(query), native(query))
    with pytest.raises(ConfigurationError, match="missing runtime reference"):
        build_component(descriptor, references={"gp": model})


def test_configured_pairwise_mc_posterior_variance():
    from botorch.acquisition.active_learning import PairwiseMCPosteriorVariance
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.sampling.normal import SobolQMCNormalSampler

    model = build_component(
        config(
            "model",
            "PairwiseGP",
            datapoints=[[0.0], [0.5], [1.0]],
            comparisons=[[2, 1], [1, 0], [2, 0]],
        )
    ).eval()
    objective = GenericMCObjective(lambda samples, X=None: samples.squeeze(-1).sigmoid())
    descriptor = config(
        "acquisition",
        "PairwiseMCPosteriorVariance",
        model={"$ref": "gp"},
        objective={"$ref": "link"},
        sampler=config("sampler", "SobolQMCNormalSampler", sample_shape=[16], seed=7),
    )
    configured = build_component(
        json.loads(json.dumps(descriptor)), references={"gp": model, "link": objective}
    )
    native = PairwiseMCPosteriorVariance(
        model, objective, SobolQMCNormalSampler(torch.Size([16]), seed=7)
    )
    query = torch.tensor([[[0.2], [0.8]], [[0.3], [0.6]]], dtype=torch.double)
    actual = configured(query)
    assert type(configured) is type(native)
    assert actual.shape == (2,)
    assert torch.isfinite(actual).all()
    assert (actual >= 0).all()
    torch.testing.assert_close(actual, native(query))
    with pytest.raises(RuntimeError, match="multiple of 2"):
        configured(query[:, :1])


@pytest.mark.parametrize("fixed_noise", [False, True])
def test_configured_regression_fit_and_posterior_parity(fixed_noise):
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood

    from robotorchan.models.factory import get_model_constructor

    X = [[0.0], [0.25], [0.5], [0.75], [1.0]]
    Y = [[0.0], [0.7], [1.0], [0.6], [0.1]]
    params = {"train_X": X, "train_Y": Y}
    if fixed_noise:
        params["train_Yvar"] = [[0.01]] * len(X)
    descriptor = config("model", "SingleTaskGP", **params)
    torch.manual_seed(17)
    configured = build_component(json.loads(json.dumps(descriptor)))
    torch.manual_seed(17)
    native = get_model_constructor("SingleTaskGP")(
        **{key: torch.tensor(value, dtype=torch.double) for key, value in params.items()}
    )
    assert type(configured) is type(native)
    for model in (configured, native):
        torch.manual_seed(23)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll, optimizer_kwargs={"options": {"maxiter": 10}})
        model.eval()
    query = torch.tensor([[0.15], [0.45], [0.85]], dtype=torch.double)
    for observation_noise in (False, True):
        actual = configured.posterior(query, observation_noise=observation_noise)
        expected = native.posterior(query, observation_noise=observation_noise)
        assert torch.isfinite(actual.mean).all()
        assert (actual.variance >= 0).all()
        torch.testing.assert_close(actual.mean, expected.mean)
        torch.testing.assert_close(actual.variance, expected.variance)


@pytest.mark.parametrize(
    "name,extra",
    [
        ("MixedSingleTaskGP", {"cat_dims": [1]}),
        ("PCAGP", {"n_components": 1}),
    ],
)
def test_configured_specialized_regression_fit_parity(name, extra):
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood

    from robotorchan.models.factory import get_model_constructor

    X = [[0.0, 0.0], [0.2, 1.0], [0.5, 0.0], [0.8, 1.0], [1.0, 0.0]]
    Y = [[0.0], [0.3], [1.0], [0.6], [0.1]]
    descriptor = config("model", name, train_X=X, train_Y=Y, **extra)
    torch.manual_seed(17)
    configured = build_component(json.loads(json.dumps(descriptor)))
    torch.manual_seed(17)
    native = get_model_constructor(name)(
        train_X=torch.tensor(X, dtype=torch.double),
        train_Y=torch.tensor(Y, dtype=torch.double),
        **extra,
    )
    assert type(configured) is type(native)
    for model in (configured, native):
        torch.manual_seed(23)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll, optimizer_kwargs={"options": {"maxiter": 10}})
        model.eval()
    query = torch.tensor([[0.15, 0.0], [0.45, 1.0], [0.85, 0.0]], dtype=torch.double)
    actual = configured.posterior(query)
    expected = native.posterior(query)
    assert torch.isfinite(actual.mean).all()
    assert (actual.variance >= 0).all()
    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.variance, expected.variance)


@pytest.mark.parametrize(
    "name,num_classes",
    [
        ("BinarySingleTaskGPClassifier", 2),
        ("MulticlassSingleTaskGPClassifier", 3),
        ("OrdinalSingleTaskGPClassifier", 3),
    ],
)
def test_configured_gp_classifier_fit_parity(name, num_classes):
    from robotorchan.models.factory import get_model_constructor

    X = [[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]]
    Y = [0, 0, 1, 1, 0, 1] if num_classes == 2 else [0, 1, 2, 0, 1, 2]
    extra = {} if num_classes == 2 else {"num_classes": num_classes}
    descriptor = config("model", name, train_X=X, train_Y=Y, inducing_points=3, **extra)
    torch.manual_seed(17)
    configured = build_component(json.loads(json.dumps(descriptor)))
    torch.manual_seed(17)
    native = get_model_constructor(name)(
        train_X=torch.tensor(X, dtype=torch.double),
        train_Y=torch.tensor(Y, dtype=torch.long),
        inducing_points=3,
        **extra,
    )
    assert type(configured) is type(native)
    for model in (configured, native):
        torch.manual_seed(23)
        model.fit(epochs=3)
        model.eval()
    query = torch.tensor([[0.1], [0.5], [0.9]], dtype=torch.double)
    torch.manual_seed(31)
    actual = configured.predict_proba(query)
    torch.manual_seed(31)
    expected = native.predict_proba(query)
    assert actual.shape == (3, num_classes)
    assert torch.isfinite(actual).all()
    assert (actual >= 0).all()
    torch.testing.assert_close(actual.sum(dim=-1), actual.new_ones(3))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "name,parameter",
    [
        ("ClassificationModelList", "models"),
        ("HeterogeneousModel", "models"),
        ("ModelListGP", "models"),
        ("GPBinaryClassificationEnsemble", "members"),
        ("HeterogeneousBinaryClassificationEnsemble", "members"),
        ("MulticlassClassificationEnsemble", "members"),
        ("OrdinalClassificationEnsemble", "members"),
    ],
)
def test_configuration_positional_array_audit(name, parameter):
    from robotorchan.discovery import configuration_parameter_audit

    report = configuration_parameter_audit("model", name)
    assert report["positional_array_adapters"] == [parameter]
    assert not report["config_only"]
    assert not report["native_required_only"]
    assert parameter not in report["variadic_keyword_candidates"]
