"""Resolve public model constructors without changing their training contracts."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from types import ModuleType
from typing import Any

from robotorchan.models.capabilities import DocumentationLinks
from robotorchan.models.registry import MODEL_REGISTRY

# Public exports that are metadata, likelihoods, posteriors or utilities rather
# than model constructors. Do not infer capabilities from class names.
_NON_MODELS = frozenset(
    {
        "DocumentationLinks",
        "HighDimensionalStrategy",
        "InferenceType",
        "InputType",
        "ModelCapabilities",
        "ModelRegistryEntry",
        "PosteriorSamplingType",
        "RobustnessType",
        "TaskType",
        "UnsupportedModelOperationError",
        "ClassificationEnsemblePosterior",
        "ClassificationInputUncertaintyType",
        "ClassificationLikelihoodFamily",
        "ClassificationMetadata",
        "ClassificationModelRegistryEntry",
        "ClassificationProbabilityPosterior",
        "ClassificationProbabilityRiskType",
        "ClassificationReliabilityEvaluator",
        "ClassificationRobustnessType",
        "ClassificationUncertaintyIntegration",
        "ClassificationUncertaintyTarget",
        "ContaminatedBernoulliLikelihood",
        "InputDependentLabelNoiseLikelihood",
        "LabelNoiseBernoulliLikelihood",
        "LabelNoiseOrderedProbitLikelihood",
        "LatentOutputStructure",
        "OrderedProbitLikelihood",
        "ProbabilityCalibrator",
        "RobustClassificationMetadata",
        "RobustProbabilityTransform",
        "SplitConformalClassifier",
        "TemperatureScalingCalibrator",
        "UncertainClassificationMetadata",
    }
)

# Public constructors outside the two aggregate namespaces. Import only on
# resolution so optional causal dependencies are not required by list_models.
_SPECIAL_MODELS = {
    "BOCSSurrogate": "robotorchan.models.standard.bocs",
    "COMBOSurrogate": "robotorchan.models.standard.combo",
    "RGPEModel": "robotorchan.optim.transfer.rgpe_model",
    "InterventionGPSurrogate": "robotorchan.causal.surrogate",
    "GPStructuralCausalModel": "robotorchan.causal.gp_scm",
    "StructuralCausalModel": "robotorchan.causal.scm",
    "CensoredSingleTaskGP": "robotorchan.models.temporal.censored",
    "ColoredNoiseStateSpaceGP": "robotorchan.models.temporal.colored_noise",
    "GPStateSpaceModel": "robotorchan.models.temporal.gpssm",
    "LongFormatMultiOutputGP": "robotorchan.models.temporal.lmc",
    "MultiOutputColoredNoiseStateSpaceGP": "robotorchan.models.temporal.multioutput_colored_noise",
    "MultiOutputStateSpaceMaternGP": "robotorchan.models.temporal.multivariate_state",
    "ScenarioMomentGP": "robotorchan.models.temporal.scenario",
    "StateSpaceMaternGP": "robotorchan.models.temporal.state_space",
    "StreamingVariationalGP": "robotorchan.models.temporal.streaming",
    "TemporalBinaryGraphGP": "robotorchan.models.temporal.combinatorial",
}


def public_constructors(models: ModuleType, classification: ModuleType) -> dict[str, type]:
    """Collect concrete constructors from the public facade namespaces."""
    constructors: dict[str, type] = {}
    for namespace in (models, classification):
        for name in namespace.__all__:
            if name in _NON_MODELS or name.endswith("Mixin"):
                continue
            candidate = getattr(namespace, name)
            if not isinstance(candidate, type) or inspect.isabstract(candidate):
                continue
            if name in constructors and constructors[name] is not candidate:
                raise RuntimeError(f"Conflicting public model name: {name!r}")
            constructors[name] = candidate

    # Preserve existing classification IDs; class names are public names,
    # not independently maintained aliases or copied capability metadata.
    for name, entry in classification.CLASSIFICATION_MODEL_REGISTRY.items():
        if name in constructors and constructors[name] is not entry.model_class:
            raise RuntimeError(f"Conflicting registered model name: {name!r}")
        constructors[name] = entry.model_class

    # A registry entry without a constructor is a programming error, not a
    # reason to silently omit a supported model from the factory.
    missing = MODEL_REGISTRY.keys() - constructors.keys() - _SPECIAL_MODELS.keys()
    if missing:
        raise RuntimeError(f"Missing registered model constructors: {sorted(missing)}")
    return constructors


def list_model_names(constructors: dict[str, type]) -> tuple[str, ...]:
    """List accepted public model names and existing classification IDs.

    Listing indicates constructor availability, not verified workflow
    compatibility or the installation of optional dependencies.
    """
    return tuple(sorted(constructors.keys() | _SPECIAL_MODELS.keys()))


def resolve_model_class(name: str, constructors: dict[str, type]) -> type:
    """Resolve an existing public model class by its exact name or registry ID."""
    if name in _SPECIAL_MODELS:
        return getattr(import_module(_SPECIAL_MODELS[name]), name)
    try:
        return constructors[name]
    except KeyError as error:
        raise KeyError(f"Unknown model {name!r}. Use list_models() for available names.") from error


@dataclass(frozen=True, slots=True)
class ModelBuilderRegistryEntry:
    """Constructor-dependent metadata; not a fixed ModelCapabilities instance."""

    name: str
    public_name: str
    module: str
    description: str
    limitations: tuple[str, ...]
    input_contract: str
    output_contract: str
    history_contract: str
    documentation: DocumentationLinks


def _builder_entry(
    name: str,
    public_name: str,
    module: str,
    description: str,
    limitation: str,
    inputs: str,
    outputs: str,
    history: str,
) -> ModelBuilderRegistryEntry:
    return ModelBuilderRegistryEntry(
        name,
        public_name,
        f"robotorchan.models.temporal.{module}",
        description,
        (limitation,),
        inputs,
        outputs,
        history,
        DocumentationLinks(
            "docs/capability_workflow.md",
            "docs/theory/dynamic_bo.md",
            "examples/notebooks/91_temporal_factory.ipynb",
        ),
    )


# Builder contracts depend on arguments and are deliberately separate from the
# fixed model class registry used by the static recommendation engine.
MODEL_BUILDER_REGISTRY = {
    entry.name: entry
    for entry in (
        *(
            ModelBuilderRegistryEntry(
                name,
                public,
                "robotorchan.functional." + module,
                "Functional regression using the native GP selected by the representation.",
                ("Coordinate outputs use augmented rows. Basis outputs need complete curves.",),
                inputs,
                outputs,
                "Freeze training grids and fitted transforms across replay.",
                DocumentationLinks(
                    "docs-internal/architecture/functional-gp.md",
                    "docs-internal/architecture/functional-gp.md",
                    "examples/notebooks/18_reduced_gp.ipynb",
                ),
            )
            for name, public, module, inputs, outputs in (
                (
                    "make_functional_input_gp",
                    "FunctionalInputGP",
                    "inputs",
                    "packed profiles and settings",
                    "scalar regression",
                ),
                (
                    "make_functional_output_gp",
                    "FunctionalOutputGP",
                    "outputs",
                    "continuous",
                    "coordinate or decoded curve",
                ),
                (
                    "make_function_to_function_gp",
                    "FunctionToFunctionGP",
                    "paired",
                    "packed profiles and settings",
                    "coordinate or decoded curve",
                ),
            )
        ),
        _builder_entry(
            "make_dynamic_gp",
            "DynamicGP",
            "dynamic",
            "Scalar dynamic GP; categorical coordinates choose the native mixed GP.",
            "Arrival filtering; optional history window, restart or known-noise discounting.",
            "continuous or mixed",
            "scalar regression",
            "filtered by decision time",
        ),
        _builder_entry(
            "make_dynamic_model_list",
            "DynamicModelList",
            "multiobjective",
            "Independent dynamic GP per output.",
            "No learned inter-output covariance; fit each member.",
            "continuous or mixed",
            "independent regression outputs",
            "filtered by decision time",
        ),
        _builder_entry(
            "make_temporal_decoupled_model",
            "TemporalDecoupledModel",
            "decoupled",
            "Independent regression GPs with output-specific resolved histories.",
            "Requires resolved observations for each output; "
            "fidelity and category coordinates exclude time.",
            "continuous or mixed",
            "independent regression outputs",
            "output-specific resolved history",
        ),
        _builder_entry(
            "make_temporal_heterogeneous_model",
            "TemporalHeterogeneousModel",
            "heterogeneous",
            "Independent regression, binary, multiclass and ordinal children.",
            "Explicit families and class counts; "
            "no native categorical-input kernel for classifier children.",
            "continuous",
            "heterogeneous outputs",
            "output-specific resolved history",
        ),
        _builder_entry(
            "make_temporal_binary_graph_gp",
            "TemporalBinaryGraphFromHistory",
            "combinatorial",
            "Binary graph covariance times temporal exponential.",
            "All non-time coordinates are binary; scalar regression.",
            "binary decisions with continuous time",
            "scalar regression",
            "filtered by decision time",
        ),
        _builder_entry(
            "make_temporal_ski_gp",
            "TemporalSKI",
            "scalable",
            "Structured kernel interpolation on the time coordinate.",
            "Explicit grid size and bounds; caller supplies available observations.",
            "continuous",
            "scalar regression",
            "caller-filtered",
        ),
        _builder_entry(
            "make_temporal_svgp",
            "TemporalSVGP",
            "scalable",
            "Temporal inducing-point variational GP.",
            "Explicit inducing count; mixed rows fixed by default; caller filters history.",
            "continuous or mixed",
            "scalar regression",
            "caller-filtered",
        ),
        _builder_entry(
            "make_temporal_multioutput_svgp",
            "TemporalMultioutputSVGP",
            "scalable",
            "Independent temporal variational members.",
            "Fit members separately; no learned inter-output covariance.",
            "continuous or mixed",
            "independent regression outputs",
            "caller-filtered",
        ),
        _builder_entry(
            "make_temporal_local_gp",
            "TemporalLocalGP",
            "scalable",
            "Local GP around a temporal center.",
            "Optional cutoff; caller ensures observation availability.",
            "continuous or mixed",
            "scalar regression",
            "caller-filtered",
        ),
        _builder_entry(
            "make_temporal_weighted_gp",
            "TemporalWeightedGP",
            "weighted",
            "Known-noise exact GP with temporal discounting.",
            "Positive physical variances required; time cutoff alone is not arrival filtering.",
            "continuous or mixed",
            "scalar regression",
            "caller-filtered arrival history",
        ),
        _builder_entry(
            "make_multioutput_streaming_gp",
            "MultioutputStreamingFromFittedGPs",
            "online_multioutput",
            "Compress fitted scalar variational members into streaming models.",
            "Requires evaluated untransformed Gaussian SVGP members; no automatic refit.",
            "depends on supplied members",
            "independent regression outputs",
            "fitted members",
        ),
    )
}


_MODEL_PUBLIC_BUILDER_NAMES = {
    entry.public_name: entry.name for entry in MODEL_BUILDER_REGISTRY.values()
}


def list_model_builders(*, canonical: bool = False) -> tuple[str, ...]:
    """List named model builders separately from concrete model classes."""
    if canonical:
        return tuple(sorted(_MODEL_PUBLIC_BUILDER_NAMES))
    return tuple(sorted(MODEL_BUILDER_REGISTRY))


def get_model_builder_registry_entry(name: str, /) -> ModelBuilderRegistryEntry:
    """Return immutable metadata describing the builder's input and history contract."""
    return MODEL_BUILDER_REGISTRY[_MODEL_PUBLIC_BUILDER_NAMES.get(name, name)]


def get_model_builder(name: str, /) -> Callable[..., Any]:
    """Resolve the original builder without importing unrelated model modules."""
    try:
        entry = get_model_builder_registry_entry(name)
    except KeyError as error:
        raise KeyError(f"Unknown model builder {name!r}. Use list_model_builders().") from error
    return getattr(import_module(entry.module), entry.name)


@cache
def _factory_constructors() -> dict[str, type]:
    # Discovery belongs at the public facade, not in implementation modules.
    return public_constructors(
        import_module("robotorchan.models"),
        import_module("robotorchan.models.classification"),
    )


def list_models(*, include_builders: bool = False) -> tuple[str, ...]:
    """List concrete model names; optionally include registered builder names."""
    names = list_model_names(_factory_constructors())
    if include_builders:
        return tuple(sorted(set(names) | set(list_model_builders(canonical=True))))
    return names


def get_model_class(name: str, /) -> type:
    """Resolve a public model constructor by exact name or registry ID."""
    return resolve_model_class(name, _factory_constructors())


def get_model_constructor(name: str, /) -> Callable[..., Any]:
    """Resolve the original class or builder, retaining its actual signature."""
    if name in list_model_builders() or name in list_model_builders(canonical=True):
        return get_model_builder(name)
    return get_model_class(name)
