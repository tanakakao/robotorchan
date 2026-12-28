"""Explainable recommendations built from capability compatibility facts."""

from dataclasses import dataclass
from importlib import import_module
from inspect import Parameter, signature

from robotorchan.acquisition.capabilities import AcquisitionPurpose
from robotorchan.acquisition.compatibility import (
    check_model_acquisition_compatibility,
)
from robotorchan.acquisition.factory import get_acquisition_constructor, list_acquisitions
from robotorchan.acquisition.optimizer_compatibility import (
    CandidateOptimizer,
    check_acquisition_optimizer_compatibility,
)
from robotorchan.acquisition.registry import (
    ACQUISITION_REGISTRY,
    TEMPORAL_ACQUISITIONS,
    TEMPORAL_MASKED_ACQUISITIONS,
)
from robotorchan.models.capabilities import InputType
from robotorchan.models.classification.registry import (
    CLASSIFICATION_MODEL_REGISTRY,
    get_classification_model_entry,
)
from robotorchan.models.registry import MODEL_REGISTRY
from robotorchan.optim.capabilities import OPTIMIZER_CAPABILITIES
from robotorchan.optim.factory import create_optimizer, list_optimizers, list_temporal_optimizers
from robotorchan.optim.search_factory import list_search_strategies, resolve_search_strategy
from robotorchan.workflow.components import SelectionStatus, evaluate_component_inventory
from robotorchan.workflow.problem import ObjectiveType, OutputType, ProblemPurpose, ProblemSpec
from robotorchan.workflow.selector import select_compatible_models


@dataclass(frozen=True, slots=True)
class Recommendation:
    """A compatible model/acquisition combination with traceable rationale."""

    model_name: str
    acquisition_name: str | None
    rationale: tuple[str, ...]


def recommend_compatible_workflows(spec: ProblemSpec) -> tuple[Recommendation, ...]:
    """Return compatible workflows without scoring or ranking candidates."""
    models = select_compatible_models(spec)
    recommendations: list[Recommendation] = []
    for model_name in models:
        for acquisition_name, entry in ACQUISITION_REGISTRY.items():
            capabilities = entry.capabilities
            if acquisition_name in TEMPORAL_ACQUISITIONS and not spec.temporal:
                continue
            if (
                spec.deadline_aware
                or spec.forecast_context
                or acquisition_name in TEMPORAL_MASKED_ACQUISITIONS
            ):
                continue  # This legacy selector does not represent temporal optimizer contracts.
            expected_purpose = (
                AcquisitionPurpose.BAYESIAN_OPTIMIZATION
                if spec.purpose is ProblemPurpose.BAYESIAN_OPTIMIZATION
                else AcquisitionPurpose.ACTIVE_LEARNING
            )
            if capabilities.purpose is not expected_purpose:
                continue
            if (
                spec.purpose is ProblemPurpose.BAYESIAN_OPTIMIZATION
                and spec.objective_type is ObjectiveType.MULTI
                and not capabilities.supports_multi_objective
            ):
                continue
            if (
                spec.purpose is ProblemPurpose.BAYESIAN_OPTIMIZATION
                and spec.objective_type is ObjectiveType.SINGLE
                and capabilities.supports_multi_objective
            ):
                continue
            if spec.constrained and not capabilities.supports_constraints:
                continue
            if capabilities.requires_multi_fidelity and not spec.multi_fidelity:
                continue
            if capabilities.max_q is not None and spec.q > capabilities.max_q:
                continue
            if spec.output_type is OutputType.MULTI and not capabilities.supports_multi_output:
                continue
            if spec.output_type is OutputType.MULTI and capabilities.requires_single_output:
                continue
            result = check_model_acquisition_compatibility(
                model_name, acquisition_name, multi_output=spec.output_type is OutputType.MULTI
            )
            if not result.compatible:
                continue
            recommendations.append(
                Recommendation(
                    model_name=model_name,
                    acquisition_name=acquisition_name,
                    rationale=(
                        "model satisfies the declared problem capabilities",
                        "acquisition is statically compatible with the model",
                    ),
                )
            )
    return tuple(recommendations)


def _model_registry_id(model: str) -> str:
    if model in MODEL_REGISTRY:
        return model
    try:
        return get_classification_model_entry(model).model_id
    except KeyError:
        return model


@dataclass(frozen=True, slots=True)
class WorkflowCompatibility:
    """Static decision for a named workflow, not a runtime validation."""

    status: SelectionStatus
    reasons: tuple[str, ...]
    conditions: tuple[str, ...]


def check_compatibility(
    spec: ProblemSpec,
    *,
    model: str,
    acquisition: str,
    optimizer: str | None = None,
    search_strategy: str | None = None,
) -> WorkflowCompatibility:
    """Compose existing capability rules without constructing or fitting objects."""
    if optimizer is not None and optimizer.lower() in OPTIMIZER_CAPABILITIES:
        optimizer = optimizer.lower()
    inventory = evaluate_component_inventory(
        spec,
        models=(model,),
        acquisitions=(acquisition,),
        optimizers=(optimizer,) if optimizer is not None else (),
        search_strategies=(search_strategy,) if search_strategy is not None else (),
    )
    reasons: list[str] = []
    conditions: list[str] = []
    unknown = False
    if spec.temporal:
        if optimizer is not None and optimizer not in list_temporal_optimizers():
            reasons.append("requires a temporal optimizer that fixes evaluation time")
        if search_strategy is not None:
            reasons.append("no verified time-aware search strategy integration")
        conditions.append("validate decision time, target time and observation availability")
        if spec.forecast_context:
            conditions.append("validate scenario weights and all-scenario candidate feasibility")
            conditions.append("fix exogenous context coordinates and validate wrapped utility")
    if spec.decoupled:
        masked_entry = ACQUISITION_REGISTRY.get(acquisition)
        if masked_entry is None or not masked_entry.capabilities.supports_decoupled:
            reasons.append("requires a verified masked acquisition")
        if spec.masked_pending and (
            masked_entry is None or not masked_entry.capabilities.supports_masked_pending
        ):
            reasons.append("requires masked pending evaluation support")
        required_optimizer = (
            "optimize_temporal_decoupled"
            if acquisition in TEMPORAL_MASKED_ACQUISITIONS
            else "optimize_acqf_decoupled"
        )
        allowed_optimizers = {required_optimizer}
        if spec.temporal and acquisition not in TEMPORAL_MASKED_ACQUISITIONS:
            reasons.append("requires a temporal masked acquisition for decoupled evaluation")
        if acquisition in TEMPORAL_MASKED_ACQUISITIONS and spec.multi_fidelity:
            allowed_optimizers.update(
                ("optimize_temporal_mixed_fidelity", "optimize_temporal_output_fidelity")
            )
        if optimizer not in allowed_optimizers or search_strategy is not None:
            reasons.append("requires the dedicated decoupled optimizer without a search strategy")
        conditions.append("validate output-specific training data and evaluation masks")
    for group in (
        inventory.models,
        inventory.acquisitions,
        inventory.optimizers,
        inventory.search_strategies,
    ):
        for item in group:
            messages = [f"{item.name}: {reason}" for reason in item.reasons]
            if item.status is SelectionStatus.INCOMPATIBLE:
                reasons.extend(messages)
            elif item.status is SelectionStatus.UNKNOWN:
                unknown = True
                conditions.extend(messages)
            else:
                conditions.extend(messages)
    if acquisition in (
        "CurveImprovement",
        "make_curve_improvement",
        "CurveKnowledgeGradient",
    ) and model not in (
        "FunctionalOutputGP",
        "FunctionToFunctionGP",
        "make_functional_output_gp",
        "make_function_to_function_gp",
    ):
        reasons.append("requires a verified functional response builder")
    model_id = _model_registry_id(model)
    registered_model = model_id in MODEL_REGISTRY or model_id in CLASSIFICATION_MODEL_REGISTRY
    entry = ACQUISITION_REGISTRY.get(acquisition)
    if acquisition in TEMPORAL_MASKED_ACQUISITIONS:
        gaussian = acquisition in (
            "TemporalDecoupledInformationGain",
            "TemporalDecoupledKnowledgeGradient",
        )
        expected_model = "ModelListGP" if gaussian else "HeterogeneousModel"
        expected_builder = (
            "make_temporal_decoupled_model" if gaussian else "make_temporal_heterogeneous_model"
        )
        from robotorchan.models.factory import get_model_builder_registry_entry

        expected_public_name = get_model_builder_registry_entry(expected_builder).public_name
        if model not in (expected_model, expected_builder, expected_public_name):
            reasons.append(f"requires {expected_model} for temporal masked acquisition")
        conditions.append("validate independent child posteriors and temporal arrival history")
    elif registered_model and entry is not None:
        pair = check_model_acquisition_compatibility(
            model_id, acquisition, multi_output=spec.output_type is OutputType.MULTI
        )
        reasons.extend(pair.reasons)
    else:
        conditions.append("model/acquisition posterior contract requires explicit validation")
    if optimizer is not None and search_strategy is not None:
        if search_strategy == "TuRBOStrategy":
            if optimizer not in OPTIMIZER_CAPABILITIES:
                reasons.append("TuRBO requires a scalar dispatcher optimizer name")
            elif spec.input_type is InputType.MIXED:
                reasons.append("TuRBO mixed path owns its optimizer selection")
            else:
                conditions.append("pass optimizer to the TuRBO constructor")
        elif (
            search_strategy == "OriginalSpaceStrategy"
            and optimizer in ("botorch", "optimize_acqf_botorch")
        ) or (
            search_strategy == "MixedSpaceStrategy"
            and optimizer in ("botorch", "optimize_acqf_mixed_botorch")
        ):
            conditions.append("strategy owns the matching BoTorch optimization path")
        else:
            reasons.append("strategy does not expose the specified optimizer selection")
    if model in ("GPStructuralCausalModel", "StructuralCausalModel", "InterventionGPSurrogate"):
        reasons.append("use the dedicated causal workflow or extract its native BoTorch model")
    if (
        optimizer
        in ("optimize_acqf_mixed_botorch", "optimize_acqf_mixed_ga", "optimize_acqf_mixed_cmaes")
        and spec.input_type is not InputType.MIXED
    ):
        reasons.append("dedicated mixed optimizer requires a mixed domain")
    if optimizer == "optimize_acqf_botorch" and spec.input_type is InputType.MIXED:
        reasons.append("continuous BoTorch backend does not enumerate mixed assignments")
    if optimizer in ("optimize_vector_nsga2", "optimize_vector_nsga2_mixed"):
        reasons.append("vector optimizer does not consume a scalar acquisition")
    if entry is None and optimizer == "optimize_mixed_one_shot_acqf":
        conditions.append("wrapped acquisition must implement the one-shot contract")
    if entry is not None:
        if optimizer == "optimize_mixed_one_shot_acqf":
            backend = CandidateOptimizer.MIXED_ONE_SHOT
        elif optimizer in (
            "random",
            "sobol",
            "de",
            "ga",
            "cmaes",
            "pso",
            "optimize_temporal_alternating",
            "optimize_temporal_discrete",
            "optimize_temporal_hamming",
            "optimize_temporal_mixed_fidelity",
            "optimize_temporal_output_fidelity",
            "optimize_temporal_safe_acqf",
        ):
            backend = CandidateOptimizer.DERIVATIVE_FREE
        elif (
            optimizer in ("optimize_acqf_decoupled", "optimize_temporal_decoupled")
            and entry.capabilities.requires_derivative_free
        ):
            backend = CandidateOptimizer.DERIVATIVE_FREE
            conditions.append("select a derivative-free backend in the decoupled optimizer")
        elif (
            optimizer == "optimize_acqf_decoupled"
            and spec.input_type is InputType.MIXED
            and entry.capabilities.one_shot
        ):
            backend = CandidateOptimizer.MIXED_ONE_SHOT
            conditions.append("requires supported mixed one-shot assignments")
        elif optimizer == "optimize_acqf_at_time" and entry.capabilities.requires_derivative_free:
            backend = CandidateOptimizer.DERIVATIVE_FREE
            conditions.append("select a derivative-free backend in time-fixed optimization")
        elif spec.input_type is InputType.MIXED:
            backend = CandidateOptimizer.MIXED
        else:
            backend = CandidateOptimizer.CONTINUOUS
        if optimizer is not None:
            pair_optimizer = check_acquisition_optimizer_compatibility(
                acquisition, backend, q=spec.q
            )
            reasons.extend(pair_optimizer.reasons)
        if entry.capabilities.one_shot and optimizer not in (
            None,
            "botorch",
            "optimize_acqf_botorch",
            "optimize_mixed_one_shot_acqf",
            "optimize_acqf_decoupled",
        ):
            reasons.append("optimizer has no verified one-shot augmented-batch path")
        if entry.capabilities.one_shot and search_strategy not in (
            None,
            "OriginalSpaceStrategy",
        ):
            reasons.append("strategy has no verified one-shot augmented-batch path")
    if reasons:
        status = SelectionStatus.INCOMPATIBLE
    elif unknown:
        status = SelectionStatus.UNKNOWN
    elif conditions:
        status = SelectionStatus.CONDITIONAL
    else:
        status = SelectionStatus.COMPATIBLE
    return WorkflowCompatibility(status, tuple(reasons), tuple(conditions))


@dataclass(frozen=True, slots=True)
class WorkflowRecommendation:
    model_name: str
    acquisition_name: str
    optimizer_name: str | None
    search_strategy_name: str | None
    compatibility: WorkflowCompatibility
    rationale: tuple[str, ...]

    def required_arguments(self) -> dict[str, tuple[str, ...] | None]:
        """Report required inputs for the canonical call of each component.

        Scalar dispatch accepts bounds or variable_space; report bounds as the
        canonical domain input and q as required. Other components use their
        original signatures. None means introspection is unavailable.
        """
        models = import_module("robotorchan.models")
        model_constructor = models.get_model_constructor(self.model_name)
        acquisition_constructor = get_acquisition_constructor(self.acquisition_name)
        result = {
            "model": _required_parameters(model_constructor),
            "acquisition": _required_parameters(acquisition_constructor),
        }
        if self.optimizer_name is not None:
            if self.optimizer_name.lower() in OPTIMIZER_CAPABILITIES:
                result["optimizer"] = ("acq_function", "bounds", "q")
            else:
                result["optimizer"] = _required_parameters(create_optimizer(self.optimizer_name))
        if self.search_strategy_name is not None:
            result["search_strategy"] = _required_parameters(
                resolve_search_strategy(self.search_strategy_name)
            )
        return result


def _required_parameters(constructor: object) -> tuple[str, ...] | None:
    try:
        parameters = signature(constructor).parameters.values()
    except (TypeError, ValueError):
        return None
    return tuple(
        parameter.name
        for parameter in parameters
        if parameter.default is Parameter.empty
        and parameter.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
    )


def recommend(
    spec: ProblemSpec,
    *,
    model: str | None = None,
    acquisition: str | None = None,
    optimizer: str | None = None,
    search_strategy: str | None = None,
) -> tuple[WorkflowRecommendation, ...]:
    """Enumerate unranked candidates; use auto to enumerate optimizer or strategy names."""
    if optimizer is not None and optimizer.lower() in OPTIMIZER_CAPABILITIES:
        optimizer = optimizer.lower()
    if optimizer is None and search_strategy is None:
        if spec.temporal and spec.decoupled:
            optimizer = {
                "candidate": "optimize_temporal_mixed_fidelity",
                "output": "optimize_temporal_output_fidelity",
            }.get(spec.fidelity_granularity, "optimize_temporal_decoupled")
        else:
            optimizer = "optimize_acqf_decoupled" if spec.decoupled else "botorch"
            if spec.temporal and not spec.decoupled:
                optimizer = "optimize_acqf_at_time"
    if model == "auto":
        models = import_module("robotorchan.models")
        model_names = models.list_models(include_builders=True)
    else:
        model_names = (model,) if model is not None else select_compatible_models(spec)
    if acquisition == "auto":
        acquisition_names = list_acquisitions(include_builders=True)
    elif acquisition is None:
        acquisition_names = (
            ("ForecastAwareAcquisition",) if spec.forecast_context else tuple(ACQUISITION_REGISTRY)
        )
    else:
        acquisition_names = (acquisition,)
    if model is None and spec.temporal and spec.decoupled and spec.multi_fidelity:
        model_names = tuple(dict.fromkeys((*model_names, "ModelListGP")))
    inventory = evaluate_component_inventory(
        spec,
        models=model_names,
        acquisitions=acquisition_names,
        optimizers=(),
        search_strategies=(),
    )
    model_names = tuple(
        item.name
        for item in inventory.models
        if item.status in (SelectionStatus.COMPATIBLE, SelectionStatus.CONDITIONAL)
    )
    acquisition_names = tuple(
        item.name
        for item in inventory.acquisitions
        if item.status in (SelectionStatus.COMPATIBLE, SelectionStatus.CONDITIONAL)
    )
    pairs = (
        (model_name, acquisition_name)
        for model_name in model_names
        for acquisition_name in acquisition_names
    )
    optimizer_names = list_optimizers() if optimizer == "auto" else (optimizer,)
    strategy_names = list_search_strategies() if search_strategy == "auto" else (search_strategy,)
    results = []
    for model_name, acquisition_name in pairs:
        for optimizer_name in optimizer_names:
            for strategy_name in strategy_names:
                decision = check_compatibility(
                    spec,
                    model=model_name,
                    acquisition=acquisition_name,
                    optimizer=optimizer_name,
                    search_strategy=strategy_name,
                )
                if decision.status in (SelectionStatus.INCOMPATIBLE, SelectionStatus.UNKNOWN):
                    continue
                results.append(
                    WorkflowRecommendation(
                        model_name,
                        acquisition_name,
                        optimizer_name,
                        strategy_name,
                        decision,
                        ("static capability match; no empirical performance ranking",),
                    )
                )
    return tuple(results)
