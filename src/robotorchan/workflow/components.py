"""Static component filtering using existing registries."""

from dataclasses import dataclass
from enum import StrEnum

from robotorchan.acquisition.registry import (
    ACQUISITION_REGISTRY,
    TEMPORAL_ACQUISITIONS,
    TEMPORAL_MASKED_ACQUISITIONS,
)
from robotorchan.models.capabilities import InputType, ObservationType, TaskType
from robotorchan.models.classification.registry import get_classification_model_entry
from robotorchan.models.registry import MODEL_REGISTRY
from robotorchan.optim.capabilities import (
    BOTORCH_MIXED_OPTIMIZER_CAPABILITIES,
    BOTORCH_OPTIMIZER_CAPABILITIES,
    CMAES_OPTIMIZER_CAPABILITIES,
    DIFFERENTIAL_EVOLUTION_OPTIMIZER_CAPABILITIES,
    GENETIC_ALGORITHM_OPTIMIZER_CAPABILITIES,
    HYBRID_OPTIMIZER_CAPABILITIES,
    MIXED_CMAES_OPTIMIZER_CAPABILITIES,
    MIXED_GENETIC_ALGORITHM_OPTIMIZER_CAPABILITIES,
    MIXED_NSGA2_OPTIMIZER_CAPABILITIES,
    NSGA2_OPTIMIZER_CAPABILITIES,
    OPTIMIZER_CAPABILITIES,
    PSO_OPTIMIZER_CAPABILITIES,
    SAMPLING_OPTIMIZER_CAPABILITIES,
    TORCH_OPTIMIZER_CAPABILITIES,
    get_optimizer_capabilities,
)
from robotorchan.workflow.problem import ObjectiveType, ObservationKind, OutputType, ProblemSpec
from robotorchan.workflow.selector import model_selection_reasons


class SelectionStatus(StrEnum):
    COMPATIBLE = "compatible"
    INCOMPATIBLE = "incompatible"
    CONDITIONAL = "conditional"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ComponentSelection:
    name: str
    status: SelectionStatus
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ComponentSelections:
    models: tuple[ComponentSelection, ...]
    acquisitions: tuple[ComponentSelection, ...]
    optimizers: tuple[ComponentSelection, ...]
    search_strategies: tuple[ComponentSelection, ...]


def _result(name: str, reasons: list[str], conditions: tuple[str, ...] = ()) -> ComponentSelection:
    if reasons:
        return ComponentSelection(name, SelectionStatus.INCOMPATIBLE, tuple(reasons))
    if conditions:
        return ComponentSelection(name, SelectionStatus.CONDITIONAL, conditions)
    return ComponentSelection(name, SelectionStatus.COMPATIBLE)


def _unknown(name: str) -> ComponentSelection:
    return ComponentSelection(name, SelectionStatus.UNKNOWN, ("capability metadata unavailable",))


def _special_model(spec: ProblemSpec, name: str) -> ComponentSelection:
    if name in (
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
    ):
        reasons = []
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires regression observations")
        if not spec.temporal and name in (
            "ColoredNoiseStateSpaceGP",
            "GPStateSpaceModel",
            "MultiOutputColoredNoiseStateSpaceGP",
            "MultiOutputStateSpaceMaternGP",
            "StateSpaceMaternGP",
            "StreamingVariationalGP",
            "TemporalBinaryGraphGP",
        ):
            reasons.append("requires a temporal problem")
        if spec.preference or spec.multi_fidelity:
            reasons.append("no verified preference or multi-fidelity constructor path")
        scalar = name in (
            "StateSpaceMaternGP",
            "ColoredNoiseStateSpaceGP",
            "StreamingVariationalGP",
            "CensoredSingleTaskGP",
            "TemporalBinaryGraphGP",
        )
        if scalar and spec.output_type is OutputType.MULTI:
            reasons.append("requires scalar observations")
        if name == "TemporalBinaryGraphGP" and spec.input_type is not InputType.MIXED:
            reasons.append("requires continuous time and binary decision coordinates")
        if name in (
            "GPStateSpaceModel",
            "MultiOutputColoredNoiseStateSpaceGP",
            "MultiOutputStateSpaceMaternGP",
            "ColoredNoiseStateSpaceGP",
            "StateSpaceMaternGP",
        ):
            reasons.append("use dedicated temporal inference or forecasting workflow")
        conditions = {
            "CensoredSingleTaskGP": "requires censoring bounds and known measurement noise",
            "ColoredNoiseStateSpaceGP": "requires ordered temporal observations and noise model",
            "GPStateSpaceModel": "requires transition GP and explicit state observation model",
            "LongFormatMultiOutputGP": "requires scalar Gaussian task-indexed base model",
            "MultiOutputColoredNoiseStateSpaceGP": "requires aligned multivariate temporal data",
            "MultiOutputStateSpaceMaternGP": "requires aligned multivariate temporal data",
            "ScenarioMomentGP": "requires trained base model and valid perturbation scenarios",
            "StateSpaceMaternGP": "requires ordered scalar time series",
            "StreamingVariationalGP": "requires evaluated scalar untransformed Gaussian SVGP",
            "TemporalBinaryGraphGP": "requires binary decisions and explicit continuous time",
        }
        return _result(name, reasons, (conditions[name], "check temporal posterior contract"))
    if name in ("BOCSSurrogate", "COMBOSurrogate", "RGPEModel", "InterventionGPSurrogate"):
        reasons = []
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires regression observations")
        if spec.output_type is OutputType.MULTI or spec.preference or spec.multi_fidelity:
            reasons.append("requires scalar non-preference single-fidelity observations")
        if spec.task_type is not TaskType.SINGLE:
            reasons.append("requires single-task observations")
        if name in ("BOCSSurrogate", "COMBOSurrogate"):
            if spec.input_type is not InputType.MIXED:
                reasons.append("requires a binary discrete domain")
            conditions = ("all design coordinates must be binary",)
        elif name == "RGPEModel":
            conditions = ("requires compatible scalar Gaussian source and target models",)
        else:
            conditions = ("requires a known DAG and fixed intervention data; use native model",)
        return _result(name, reasons, conditions)
    if name in ("GPStructuralCausalModel", "StructuralCausalModel"):
        reasons = []
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires numeric causal outcomes")
        return _result(
            name,
            reasons,
            ("requires a known DAG and causal intervention workflow; not a BoTorch Model",),
        )
    if name == "HeterogeneousModel":
        return _result(name, [], ("capabilities depend on supplied heterogeneous members",))
    kinds = {
        "CalibratedBinaryClassifier": ObservationKind.BINARY,
        "CalibratedMulticlassClassifier": ObservationKind.MULTICLASS,
        "CalibratedOrdinalClassifier": ObservationKind.ORDINAL,
        "BootstrapMulticlassClassificationEnsemble": ObservationKind.MULTICLASS,
        "GPBinaryClassificationEnsemble": ObservationKind.BINARY,
        "HeterogeneousBinaryClassificationEnsemble": ObservationKind.BINARY,
        "SklearnBinaryClassifier": ObservationKind.BINARY,
        "SklearnMulticlassClassifier": ObservationKind.MULTICLASS,
    }
    if name in kinds or name == "ClassificationModelList":
        kind = kinds.get(name)
        reasons = []
        if spec.observation_kind is ObservationKind.REGRESSION or (
            kind is not None and kind is not spec.observation_kind
        ):
            reasons.append("observation kind does not match")
        return _result(name, reasons, ("capabilities depend on supplied estimator or members",))
    return _unknown(name)


def _model_builder(spec: ProblemSpec, name: str) -> ComponentSelection | None:
    from robotorchan.models.factory import get_model_builder_registry_entry

    try:
        entry = get_model_builder_registry_entry(name)
    except KeyError:
        return None
    requested_name = name
    name = entry.name
    reasons = []
    if entry.module.startswith("robotorchan.functional."):
        curve = name != "make_functional_input_gp"
        if spec.structured_output != curve:
            reasons.append("structured_output must reflect a curve response")
        if (
            spec.observation_kind is not ObservationKind.REGRESSION
            or spec.task_type is not TaskType.SINGLE
        ):
            reasons.append("requires single-task regression")
        if spec.preference or spec.decoupled or spec.robust or spec.temporal:
            reasons.append("use an explicit functional observation workflow")
        if spec.multi_fidelity and name != "make_functional_output_gp":
            reasons.append("data fidelity requires FunctionalOutputGP")
        if spec.input_type is InputType.MIXED and name != "make_functional_input_gp":
            reasons.append("requires continuous inputs")
        if spec.output_type is OutputType.MULTI and spec.objective_type is not ObjectiveType.MULTI:
            reasons.append("select one response channel")
        return _result(
            requested_name,
            reasons,
            (entry.input_contract, entry.output_contract, *entry.limitations),
        )
    if not spec.temporal:
        reasons.append("requires a temporal problem")
    heterogeneous = name == "make_temporal_heterogeneous_model"
    if not heterogeneous and spec.observation_kind is not ObservationKind.REGRESSION:
        reasons.append("requires regression observations")
    if name != "make_temporal_local_gp" and (
        (spec.output_type is OutputType.MULTI) != (entry.output_contract != "scalar regression")
    ):
        reasons.append("output structure does not match")
    if spec.decoupled and name not in (
        "make_temporal_decoupled_model",
        "make_temporal_heterogeneous_model",
    ):
        reasons.append("requires output-specific resolved history")
    if spec.multi_fidelity and name not in (
        "make_temporal_decoupled_model",
        "make_temporal_heterogeneous_model",
    ):
        reasons.append("no verified multi-fidelity builder contract")
    if spec.preference or spec.task_type is not TaskType.SINGLE:
        reasons.append("no verified preference or multitask builder contract")
    if spec.input_type is InputType.MIXED and entry.input_contract == "continuous":
        reasons.append("requires continuous inputs")
    if name == "make_temporal_binary_graph_gp" and spec.input_type is not InputType.MIXED:
        reasons.append("requires binary decisions and continuous time")
    if spec.structured_output or spec.high_dimensional or spec.robust:
        reasons.append("no verified builder contract for requested additional model structure")
    return _result(
        requested_name,
        reasons,
        (
            *entry.limitations,
            f"history: {entry.history_contract}",
            "validate builder arguments and resulting model posterior capabilities",
        ),
    )


def _model(spec: ProblemSpec, name: str) -> ComponentSelection:
    builder = _model_builder(spec, name)
    if builder is not None:
        return builder
    entry = MODEL_REGISTRY.get(name)
    kind = ObservationKind.REGRESSION
    if entry is not None:
        caps = entry.capabilities
    else:
        try:
            item = get_classification_model_entry(name)
        except KeyError:
            return _special_model(spec, name)
        caps = item.capabilities
        kind = ObservationKind(item.model_id.split(".", 1)[0])
    reasons = list(model_selection_reasons(spec, caps, kind))
    conditions = ()
    if name == "ModelListGP" and spec.temporal and spec.decoupled and spec.multi_fidelity:
        mismatch = "multi-fidelity structure does not match the problem"
        if mismatch in reasons:
            reasons.remove(mismatch)
            conditions = ("validate multi-fidelity ModelListGP children and fidelity coordinates",)
    return _result(name, reasons, conditions)


def _special_acquisition(spec: ProblemSpec, name: str) -> ComponentSelection:
    reasons = []
    if name in (
        "ForecastAwareAcquisition",
        "TemporalCostAwareAcquisition",
        "TemporalRobustAcquisition",
        "TemporalBinaryRobustAcquisition",
        "TemporalCategoricalRobustAcquisition",
    ):
        if (
            name
            in (
                "TemporalBinaryRobustAcquisition",
                "TemporalCategoricalRobustAcquisition",
            )
            and spec.input_type is not InputType.MIXED
        ):
            reasons.append("requires discrete perturbation coordinates")
        return _result(
            name,
            reasons,
            (
                "requires a compatible wrapped acquisition and explicit scenario or cost inputs",
                "inherits the wrapped acquisition's posterior, purpose and q limitations",
                "requires explicit temporal coordinate and feasibility checks",
            ),
        )
    if name in ("qHypervolumeKnowledgeGradient", "qMultiFidelityHypervolumeKnowledgeGradient"):
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires numeric regression objectives")
        if spec.purpose.value != "bayesian_optimization":
            reasons.append("purpose does not match")
        if spec.objective_type is not ObjectiveType.MULTI:
            reasons.append("requires multiple objectives")
        if spec.constrained or spec.preference:
            reasons.append("requires unconstrained numeric objectives")
        if name == "qMultiFidelityHypervolumeKnowledgeGradient" and not spec.multi_fidelity:
            reasons.append("requires multi-fidelity structure")
        return _result(
            name,
            reasons,
            (
                "requires ModelList with masked fantasy support and a reference point",
                "requires one-shot optimization with augmented candidates",
                "joint masked optimization supported; pending workflow remains unverified",
            ),
        )
    if name in ("ConstrainedExpectedImprovement", "LogConstrainedExpectedImprovement"):
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires regression objective and constraint posteriors")
        if spec.purpose.value != "bayesian_optimization":
            reasons.append("purpose does not match")
        if spec.q != 1:
            reasons.append("supports q=1 only")
        if spec.objective_type is ObjectiveType.MULTI:
            reasons.append("requires a single objective")
        if spec.preference:
            reasons.append("requires numeric objective and constraint outcomes")
        return _result(
            name,
            reasons,
            ("requires independent Gaussian outputs and explicit constraint bounds",),
        )
    if name in ("PosteriorStandardDeviation", "qPosteriorStandardDeviation"):
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires a regression posterior")
        if name == "PosteriorStandardDeviation" and spec.q != 1:
            reasons.append("supports q=1 only")
        if spec.objective_type is ObjectiveType.MULTI or spec.constrained:
            reasons.append("requires scalar unconstrained uncertainty objective")
        return _result(name, reasons, ("requires a scalar posterior or scalarization",))
    if name == "qNegIntegratedPosteriorVariance":
        if spec.purpose.value != "active_learning":
            reasons.append("purpose does not match")
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires regression posterior variance")
        return _result(
            name,
            reasons,
            ("requires fantasy conditioning and integration points; check posterior shape",),
        )
    if name == "ProjectedAcquisitionFunction":
        return _result(
            name,
            [],
            ("requires a wrapped acquisition and projection; inherits their limitations",),
        )
    if name in (
        "LogProbabilityOfFeasibility",
        "LogProbabilityOfImprovement",
        "ScalarizedPosteriorMean",
        "qAnalyticProbabilityOfImprovement",
        "qLogProbabilityOfFeasibility",
        "qLowerConfidenceBound",
        "qLowerBoundMaxValueEntropy",
        "qMultiFidelityLowerBoundMaxValueEntropy",
        "PairwiseMCPosteriorVariance",
    ):
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires numeric posterior outcomes")
        if name == "PairwiseMCPosteriorVariance":
            if spec.purpose.value != "active_learning":
                reasons.append("purpose does not match")
            if spec.q != 2:
                reasons.append("requires a pair of candidates")
            return _result(name, reasons, ("requires samples of pairwise utility differences",))
        if spec.purpose.value != "bayesian_optimization":
            reasons.append("purpose does not match")
        if spec.objective_type is ObjectiveType.MULTI:
            reasons.append("requires a scalar objective")
        if (
            name
            in (
                "LogProbabilityOfFeasibility",
                "LogProbabilityOfImprovement",
                "ScalarizedPosteriorMean",
            )
            and spec.q != 1
        ):
            reasons.append("supports q=1 only")
        if spec.constrained and name not in (
            "LogProbabilityOfFeasibility",
            "qLogProbabilityOfFeasibility",
        ):
            reasons.append("requires an unconstrained acquisition")
        if name == "qMultiFidelityLowerBoundMaxValueEntropy" and not spec.multi_fidelity:
            reasons.append("requires multi-fidelity structure")
        conditions = {
            "LogProbabilityOfFeasibility": "requires Gaussian constraint outputs and bounds",
            "LogProbabilityOfImprovement": "requires scalar Gaussian posterior and best_f",
            "ScalarizedPosteriorMean": "requires explicit output weights",
            "qAnalyticProbabilityOfImprovement": "requires joint Gaussian posterior and best_f",
            "qLogProbabilityOfFeasibility": "requires constraint callables and posterior samples",
            "qLowerConfidenceBound": "requires scalarized posterior samples and beta",
            "qLowerBoundMaxValueEntropy": "requires candidate set and entropy posterior checks",
            "qMultiFidelityLowerBoundMaxValueEntropy": "requires fidelity projection and cost",
        }
        return _result(name, reasons, (conditions[name],))
    if name == "ClassificationProbabilityAcquisition":
        if spec.observation_kind is ObservationKind.REGRESSION:
            reasons.append("requires a classifier probability of feasibility")
        if spec.purpose.value != "bayesian_optimization":
            reasons.append("optimizes feasibility rather than information gain")
        if spec.q != 1:
            reasons.append("supports q=1 only")
        if spec.objective_type is ObjectiveType.MULTI:
            reasons.append("returns a scalar feasibility score")
        return _result(name, reasons, ("requires a feasible class and probability adapter",))
    if name == "FeasibilityWeightedAcquisition":
        if spec.purpose.value != "bayesian_optimization":
            reasons.append("requires an objective optimization acquisition")
        return _result(
            name,
            reasons,
            (
                "requires an objective acquisition and classifier feasibility adapter",
                "q and objective support depend on the wrapped acquisition",
                "does not support pending candidates or joint fantasization",
                "product reduction assumes independent feasibility probabilities",
            ),
        )
    return _unknown(name)


def _acquisition_builder(spec: ProblemSpec, name: str) -> ComponentSelection | None:
    from robotorchan.acquisition.factory import get_acquisition_builder_registry_entry

    try:
        entry = get_acquisition_builder_registry_entry(name)
    except KeyError:
        return None
    requested_name = name
    name = entry.name
    reasons = []
    if name in (
        "make_calibration_information_gain",
        "make_model_discrimination_information_gain",
        "make_particle_calibration_information_gain",
    ):
        if spec.purpose.value != "active_learning":
            reasons.append("requires active learning")
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires regression observations")
        if spec.decoupled or spec.deadline_aware or spec.forecast_context or spec.preference:
            reasons.append("requires explicit non-masked numeric experimental design")
        if spec.output_type is OutputType.MULTI or spec.objective_type is ObjectiveType.MULTI:
            reasons.append("requires scalar observation design")
        if spec.constrained:
            reasons.append("requires explicit outcome constraint handling")
        return _result(requested_name, reasons, entry.limitations)
    if name in ("make_colabo_acquisition", "make_pibo_acquisition"):
        if spec.purpose.value != "bayesian_optimization":
            reasons.append("requires Bayesian optimization")
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires a scalar regression acquisition")
        if spec.output_type is OutputType.MULTI or spec.objective_type is ObjectiveType.MULTI:
            reasons.append("requires scalar output and objective")
        if spec.temporal or spec.decoupled or spec.preference or spec.constrained:
            reasons.append("no verified specialized evaluation contract")
        if name == "make_colabo_acquisition" and (
            spec.input_type is not InputType.CONTINUOUS or spec.candidate_constrained
        ):
            reasons.append("requires continuous box path optimization")
        return _result(
            requested_name,
            reasons,
            (*entry.limitations, "validate the supplied base model or acquisition"),
        )
    classification = name == "make_temporal_classification_acquisition"
    multi = name in ("make_temporal_logehvi", "make_forecast_logehvi")
    forecast = name in ("make_forecast_logei", "make_forecast_logehvi")
    if not spec.temporal:
        reasons.append("requires a temporal problem")
    if spec.decoupled or spec.deadline_aware:
        reasons.append("requires a non-masked evaluation contract")
    if spec.preference:
        reasons.append("preference observations are not supported")
    if spec.forecast_context and not forecast:
        reasons.append("requires explicit forecast scenario utility aggregation")
    if classification:
        if spec.observation_kind is ObservationKind.REGRESSION:
            reasons.append("requires classification observations")
        if spec.purpose.value != "active_learning":
            reasons.append("requires active learning")
    else:
        if spec.observation_kind is not ObservationKind.REGRESSION:
            reasons.append("requires regression observations")
        if spec.purpose.value != "bayesian_optimization":
            reasons.append("requires Bayesian optimization")
        if (spec.objective_type is ObjectiveType.MULTI) != multi:
            reasons.append("objective structure does not match")
    if (spec.output_type is OutputType.MULTI) != multi:
        reasons.append("output structure does not match")
    if spec.constrained and not multi:
        reasons.append("requires unconstrained scalar utility")
    return _result(
        requested_name,
        reasons,
        (*entry.limitations, "validate resulting acquisition, method and posterior contract"),
    )


def _acquisition(spec: ProblemSpec, name: str) -> ComponentSelection:
    if name in (
        "CurveImprovement",
        "make_curve_improvement",
        "CurveKnowledgeGradient",
        "qFunctionalVariance",
    ):
        reasons = []
        learning = name == "qFunctionalVariance"
        if (spec.purpose.value == "active_learning") != learning:
            reasons.append("functional acquisition purpose mismatch")
        if not learning and not spec.structured_output:
            reasons.append("requires a curve response")
        if (
            spec.observation_kind is not ObservationKind.REGRESSION
            or spec.objective_type is ObjectiveType.MULTI
        ):
            reasons.append("requires regression with a scalar utility")
        if name == "CurveKnowledgeGradient" and spec.q != 1:
            reasons.append("curve knowledge gradient requires q=1")
        if spec.multi_fidelity and name in ("CurveImprovement", "make_curve_improvement"):
            reasons.append("use coordinate knowledge gradient for data fidelity")
        if spec.constrained or spec.decoupled or spec.preference or spec.robust:
            reasons.append("unsupported functional acquisition combination")
        condition = {
            "CurveKnowledgeGradient": "coordinate GP and fixed target decisions",
            "qFunctionalVariance": "match response grid and coordinate mode to the posterior",
        }.get(name, "complete basis-decoded curves with a matching objective")
        return _result(name, reasons, (condition,))
    builder = _acquisition_builder(spec, name)
    if builder is not None:
        return builder
    if name in TEMPORAL_ACQUISITIONS and not spec.temporal:
        return _result(name, ["requires a temporal problem"])
    if spec.deadline_aware and name not in TEMPORAL_MASKED_ACQUISITIONS:
        return _result(name, ["requires a deadline-aware masked acquisition"])
    if spec.forecast_context and name != "ForecastAwareAcquisition":
        return _result(name, ["requires explicit forecast scenario utility aggregation"])
    entry = ACQUISITION_REGISTRY.get(name)
    if entry is None or name in (
        "qHypervolumeKnowledgeGradient",
        "qMultiFidelityHypervolumeKnowledgeGradient",
    ):
        return _special_acquisition(spec, name)
    caps = entry.capabilities
    reasons = []
    observation = (
        ObservationType.REGRESSION
        if spec.observation_kind is ObservationKind.REGRESSION
        else ObservationType.CLASSIFICATION
    )
    if observation not in caps.observation_types:
        reasons.append("observation type does not match")
    if caps.purpose.value != spec.purpose.value:
        reasons.append("purpose does not match")
    if caps.max_q is not None and spec.q > caps.max_q:
        reasons.append("requested q exceeds acquisition limit")
    if spec.objective_type is ObjectiveType.MULTI and not caps.supports_multi_objective:
        reasons.append("requires multi-objective support")
    if spec.objective_type is ObjectiveType.SINGLE and caps.supports_multi_objective:
        reasons.append("requires single-objective acquisition")
    if spec.output_type is OutputType.MULTI and (
        not caps.supports_multi_output or caps.requires_single_output
    ):
        reasons.append("requires multi-output support")
    if spec.constrained and not caps.supports_constraints:
        reasons.append("requires outcome constraint support")
    temporal_information = name in (
        "TemporalIntegratedVarianceReduction",
        "TemporalInformationGain",
        "TemporalUncertainty",
        "TemporalLevelSetReduction",
        "TemporalConditionalVarianceReduction",
        "TemporalConditionalInformationGain",
        "TemporalConditionalLevelSetReduction",
        "TemporalClassificationInformationGain",
    )
    if name in TEMPORAL_MASKED_ACQUISITIONS and not spec.decoupled:
        reasons.append("requires a decoupled evaluation contract")
    if name in TEMPORAL_MASKED_ACQUISITIONS and spec.preference:
        reasons.append("preference observations are not supported")
    if temporal_information and spec.decoupled:
        reasons.append("requires a masked acquisition for decoupled evaluations")
    if temporal_information and spec.preference:
        reasons.append("preference observations are not supported")
    if caps.requires_preference and not spec.preference:
        reasons.append("requires preference model support")
    if caps.requires_multi_fidelity and not spec.multi_fidelity:
        reasons.append("requires multi-fidelity structure")
    conditions = ("model posterior and constructor arguments must be checked", *entry.limitations)
    return _result(name, reasons, conditions)


# Reuse backend descriptors; dedicated entry points are not dispatcher aliases.
_SPECIALIST_CAPABILITIES = {
    "optimize_acqf_botorch": BOTORCH_OPTIMIZER_CAPABILITIES,
    "optimize_acqf_mixed_botorch": BOTORCH_MIXED_OPTIMIZER_CAPABILITIES,
    "optimize_acqf_cmaes": CMAES_OPTIMIZER_CAPABILITIES,
    "optimize_acqf_de": DIFFERENTIAL_EVOLUTION_OPTIMIZER_CAPABILITIES,
    "optimize_acqf_ga": GENETIC_ALGORITHM_OPTIMIZER_CAPABILITIES,
    "optimize_acqf_hybrid": HYBRID_OPTIMIZER_CAPABILITIES,
    "optimize_acqf_mixed_cmaes": MIXED_CMAES_OPTIMIZER_CAPABILITIES,
    "optimize_acqf_mixed_ga": MIXED_GENETIC_ALGORITHM_OPTIMIZER_CAPABILITIES,
    "optimize_acqf_pso": PSO_OPTIMIZER_CAPABILITIES,
    "optimize_acqf_sampling": SAMPLING_OPTIMIZER_CAPABILITIES,
    "optimize_acqf_torch": TORCH_OPTIMIZER_CAPABILITIES,
    "optimize_vector_nsga2": NSGA2_OPTIMIZER_CAPABILITIES,
    "optimize_vector_nsga2_mixed": MIXED_NSGA2_OPTIMIZER_CAPABILITIES,
}


def _optimizer(spec: ProblemSpec, name: str) -> ComponentSelection:
    from robotorchan.optim.factory import list_temporal_optimizers

    if name.lower() in OPTIMIZER_CAPABILITIES:
        name = name.lower()
    if name in list_temporal_optimizers() and not spec.temporal:
        return _result(name, ["requires a temporal problem"])
    fidelity_optimizer = {
        "batch": "optimize_temporal_decoupled",
        "candidate": "optimize_temporal_mixed_fidelity",
        "output": "optimize_temporal_output_fidelity",
    }.get(spec.fidelity_granularity)
    if fidelity_optimizer is not None and name != fidelity_optimizer:
        return _result(name, ["optimizer does not match requested fidelity granularity"])
    if name in (
        "optimize_acqf_at_time",
        "optimize_temporal_alternating",
        "optimize_temporal_discrete",
        "optimize_temporal_hamming",
        "optimize_temporal_safe_acqf",
    ):
        reasons = []
        if spec.decoupled:
            reasons.append("requires a dedicated masked optimizer for decoupled evaluations")
        if name == "optimize_temporal_alternating":
            if spec.input_type is not InputType.MIXED:
                reasons.append("requires continuous and discrete decision coordinates")
            if spec.q != 1:
                reasons.append("alternating local search supports q=1 only")
        if name == "optimize_temporal_hamming":
            if spec.input_type is not InputType.MIXED:
                reasons.append("requires discrete decision coordinates and continuous time")
            if spec.q != 1:
                reasons.append("Hamming local search supports q=1 only")
        conditions = [
            "requires explicit decision and target times and available-observation model",
            "validate fixed context coordinates and candidate constraints",
            "temporal one-shot optimization is not supported",
        ]
        if name == "optimize_temporal_alternating":
            conditions.append("requires feasible full-input restart points")
        elif name == "optimize_temporal_discrete":
            conditions.append("requires a finite decision-only pool and permutation budget")
        elif name == "optimize_temporal_hamming":
            conditions.append("requires discrete initial points and optional Hamming region")
        elif name == "optimize_temporal_safe_acqf":
            conditions.append("requires safety model and all-scenario posterior screening")
        else:
            conditions.append("validate the selected backend and mixed variable assignments")
        return _result(name, reasons, tuple(conditions))
    if name in ("optimize_temporal_mixed_fidelity", "optimize_temporal_output_fidelity"):
        reasons = [] if spec.decoupled else ["requires decoupled evaluations"]
        if not spec.multi_fidelity:
            reasons.append("requires a multi-fidelity problem")
        conditions = [
            "requires masks, fidelity levels, decision and evaluation times and budget",
            "finite derivative-free search with fixed or scenario-dependent costs",
            "one-shot acquisitions are unsupported",
        ]
        if name == "optimize_temporal_output_fidelity":
            conditions.append("constraints apply to expanded rows; no interpoint constraints")
        else:
            conditions.append("validate ordered row-specific fidelity and mask assignments")
        return _result(name, reasons, tuple(conditions))
    if name == "optimize_temporal_decoupled":
        reasons = [] if spec.decoupled else ["requires decoupled evaluations"]
        return _result(
            name,
            reasons,
            (
                "requires evaluation masks, decision clock, evaluation time and cost budget",
                "deadline-aware acquisitions require derivative-free backend",
                "validate mixed assignments, fidelity levels and candidate constraints",
            ),
        )
    if name == "optimize_acqf_decoupled":
        return _result(
            name,
            [],
            (
                "requires masked acquisition and allowed evaluation masks",
                "joint, sequential and heuristic support depends on acquisition and backend",
                "mixed, one-shot, candidate constraints and budget combinations require checks",
            ),
        )
    if name == "optimize_mixed_one_shot_acqf":
        reasons = []
        if spec.input_type is not InputType.MIXED:
            reasons.append("requires mixed categorical assignments")
        if spec.candidate_constrained:
            reasons.append("does not accept candidate constraints")
        return _result(name, reasons, ("requires one-shot acquisition and assignment budget",))
    if name == "optimize_safe_acqf":
        reasons = []
        if spec.candidate_constrained:
            reasons.append("does not accept general candidate constraints")
        return _result(name, reasons, ("requires safety model and posterior safety constraints",))
    if name == "ContextualOptimizer":
        return _result(name, [], ("requires context and compatible underlying optimizer",))
    mixed = spec.input_type is InputType.MIXED
    caps = (
        get_optimizer_capabilities(name, has_discrete=mixed)
        if name in OPTIMIZER_CAPABILITIES
        else _SPECIALIST_CAPABILITIES.get(name)
    )
    if caps is None:
        return _unknown(name)
    conditions = ["acquisition semantics and runtime arguments must be checked"]
    if mixed and name == "botorch":
        conditions.append("requires discrete dimensions or variable_space")
    reasons = []
    if name in ("optimize_vector_nsga2", "optimize_vector_nsga2_mixed"):
        if spec.objective_type is not ObjectiveType.MULTI:
            reasons.append("requires a multi-objective vector function")
        conditions.append("returns a Pareto population, not a scalar acquisition q-batch")
    if name == "optimize_acqf_mixed_botorch":
        conditions.append("requires fixed_features_list")
    if spec.input_type is InputType.MIXED and not caps.mixed:
        reasons.append("requires mixed-domain support")
    if spec.q > 1 and not caps.q_batch:
        reasons.append("requires q-batch support")
    if spec.candidate_constrained:
        if not any(
            (
                caps.linear_inequality_constraints,
                caps.linear_equality_constraints,
                caps.nonlinear_inequality_constraints,
                caps.interpoint_nonlinear_constraints,
            )
        ):
            reasons.append("requires candidate constraint support")
        conditions.append("specific constraint types and enforcement must be checked")
    return _result(name, reasons, tuple(conditions))


def _strategy(spec: ProblemSpec, name: str) -> ComponentSelection:
    if name == "MixedSpaceStrategy":
        if spec.input_type is not InputType.MIXED:
            return _result(name, ["requires mixed assignments"])
        return _result(name, [], ("requires fixed_features_list and acquisition checks",))
    if name in ("RandomSearchStrategy", "SobolSearchStrategy"):
        if spec.input_type is InputType.MIXED or spec.candidate_constrained:
            return _result(name, ["strategy does not accept mixed or constraint arguments"])
        return _result(name, [], ("acquisition semantics must be checked",))
    if name in ("HammingLocalSearchStrategy", "DiscreteTrustRegionStrategy"):
        reasons = []
        if spec.input_type is not InputType.MIXED:
            reasons.append("requires a fully discrete domain")
        if spec.q != 1:
            reasons.append("supports q=1 only")
        return _result(name, reasons, ("requires discrete space and feasible starts",))
    if name == "TreeEnsembleSearchStrategy":
        reasons = []
        if spec.candidate_constrained:
            reasons.append("does not accept candidate constraints")
        return _result(name, reasons, ("requires tree-compatible acquisition and domain setup",))
    if name == "OriginalSpaceStrategy":
        reasons = []
        if spec.input_type is InputType.MIXED:
            reasons.append("requires continuous inputs")
        return _result(name, reasons, ("requires BoTorch-compatible acquisition and constraints",))
    if name == "TuRBOStrategy":
        return _result(
            name,
            [],
            ("requires trust-region state matching q and explicit domain-specific proposal path",),
        )
    if name in (
        "ALEBOStrategy",
        "REMBOStrategy",
        "HeSBOStrategy",
        "BAxUSStrategy",
        "BAxUSThompsonSamplingStrategy",
        "LatentSpaceStrategy",
    ):
        reasons = []
        if spec.input_type is InputType.MIXED:
            reasons.append("requires continuous embedding coordinates")
        if spec.candidate_constrained:
            reasons.append("does not support unmapped candidate constraints")
        conditions = ["requires compatible embedding or reconstruction and acquisition"]
        if name == "BAxUSThompsonSamplingStrategy":
            conditions.append("requires a posterior suitable for MaxPosteriorSampling")
        return _result(name, reasons, tuple(conditions))
    return _unknown(name)


def evaluate_component_inventory(
    spec: ProblemSpec,
    *,
    models: tuple[str, ...],
    acquisitions: tuple[str, ...],
    optimizers: tuple[str, ...],
    search_strategies: tuple[str, ...],
) -> ComponentSelections:
    """Evaluate every supplied factory name independently, without ranking."""
    return ComponentSelections(
        models=tuple(_model(spec, name) for name in models),
        acquisitions=tuple(_acquisition(spec, name) for name in acquisitions),
        optimizers=tuple(_optimizer(spec, name) for name in optimizers),
        search_strategies=tuple(_strategy(spec, name) for name in search_strategies),
    )
