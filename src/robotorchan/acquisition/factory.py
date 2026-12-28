"""Resolve acquisition constructors without wrapping their implementations."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from typing import Any, TypeVar, overload

from botorch.acquisition.acquisition import AcquisitionFunction

from robotorchan.acquisition.registry import ACQUISITION_REGISTRY

# Public BoTorch modules used by the library. Discover concrete classes defined
# in these modules, not imported base classes or private implementation details.
_NATIVE_MODULES = (
    "analytic",
    "monte_carlo",
    "logei",
    "knowledge_gradient",
    "multi_step_lookahead",
    "max_value_entropy_search",
    "joint_entropy_search",
    "predictive_entropy_search",
    "preference",
    "active_learning",
    "multi_objective.analytic",
    "multi_objective.monte_carlo",
    "multi_objective.logei",
    "multi_objective.hypervolume_knowledge_gradient",
    "multi_objective.parego",
    "multi_objective.joint_entropy_search",
    "multi_objective.predictive_entropy_search",
    "multi_objective.max_value_entropy_search",
)
_LOCAL_MODULES = (
    "active_learning.bayesian_information",
    "active_learning.classification",
    "active_learning.epig",
    "active_learning.functional",
    "active_learning.joint_entropy",
    "active_learning.parameter_design",
    "active_learning.particle_information",
    "active_learning.randomized_straddle",
    "active_learning.straddle",
    "active_learning.variance",
    "classification_constraints",
    "decoupled",
    "forecast",
    "temporal.information",
    "temporal.classification",
    "temporal.cost",
    "temporal.decoupled",
    "temporal.robust",
)
_BASE_NAMES = frozenset(
    {
        "AnalyticAcquisitionFunction",
        "MultiObjectiveAnalyticAcquisitionFunction",
        "MultiObjectiveMCAcquisitionFunction",
        "MCAcquisitionFunction",
        "SampleReducingMCAcquisitionFunction",
        "LogImprovementMCAcquisitionFunction",
        "MultiObjectiveLogImprovementMCAcquisitionFunction",
        "MaxValueBase",
    }
)


@dataclass(frozen=True, slots=True)
class AcquisitionBuilderRegistryEntry:
    """Argument-dependent acquisition contract, separate from class metadata."""

    name: str
    public_name: str
    module: str
    description: str
    limitations: tuple[str, ...]


def _builder_entry(
    name: str, public_name: str, module: str, description: str, limitation: str
) -> AcquisitionBuilderRegistryEntry:
    return AcquisitionBuilderRegistryEntry(
        name, public_name, f"robotorchan.acquisition.{module}", description, (limitation,)
    )


ACQUISITION_BUILDER_REGISTRY = {
    entry.name: entry
    for entry in (
        AcquisitionBuilderRegistryEntry(
            "make_curve_improvement",
            "CurveImprovement",
            "robotorchan.optim.functional",
            "Log improvement from joint curve samples.",
            ("Requires complete decoded responses and a matching CurveObjective.",),
        ),
        _builder_entry(
            "make_model_discrimination_information_gain",
            "ModelDiscriminationInformationGain",
            "active_learning.particle_information",
            "Grouped information gain for calibrated model hypotheses.",
            "Requires external model probabilities and equally weighted within-model draws.",
        ),
        _builder_entry(
            "make_particle_calibration_information_gain",
            "ParticleCalibrationInformationGain",
            "active_learning.particle_information",
            "Particle information gain from joint calibration parameter draws.",
            "Finite Gaussian conditional mixture; fixed base samples; external posterior.",
        ),
        _builder_entry(
            "make_calibration_information_gain",
            "CalibrationInformationGain",
            "active_learning.parameter_design",
            "Local parameter information gain from a Gaussian calibration posterior.",
            "Fixed conditional covariance at the posterior mean; no GP model required.",
        ),
        _builder_entry(
            "make_colabo_acquisition",
            "ColaBO",
            "colabo",
            "Pathwise belief-weighted joint expected improvement.",
            "Unbatched scalar GP with pathwise support; continuous box; no pending fantasies.",
        ),
        _builder_entry(
            "make_pibo_acquisition",
            "PiBO",
            "prior_guided",
            "Prior-guided BO with iteration-dependent prior weighting.",
            "Base acquisition and prior must use matching log or linear scale; no one-shot.",
        ),
        _builder_entry(
            "make_dynamic_acquisition",
            "DynamicAcquisition",
            "dynamic",
            "Scalar target-time UCB or LogEI.",
            "EI needs exactly one threshold or reference set; q selects analytic or MC.",
        ),
        _builder_entry(
            "make_forecast_logei",
            "ForecastLogEI",
            "forecast",
            "Scenario-specific plug-in LogEI with shared decisions.",
            "Supply feasible same-time references; aggregate improvement in linear space.",
        ),
        _builder_entry(
            "make_temporal_logehvi",
            "TemporalLogEHVI",
            "temporal.multiobjective",
            "Native target-time constrained qLogEHVI.",
            "Maximization; predicted Pareto partition; residual constraints <= 0.",
        ),
        _builder_entry(
            "make_forecast_logehvi",
            "ForecastLogEHVI",
            "forecast",
            "Scenario-specific native constrained qLogEHVI.",
            "Shared feasible target-time pool and reference point; log aggregation.",
        ),
        _builder_entry(
            "make_temporal_classification_acquisition",
            "TemporalClassificationAcquisition",
            "temporal.classification",
            "Entropy, margin, BALD, probability variance or latent straddle.",
            "Joint BALD requires classes**q <= 256; straddle is binary only.",
        ),
    )
}


_ACQUISITION_PUBLIC_BUILDER_NAMES = {
    entry.public_name: entry.name for entry in ACQUISITION_BUILDER_REGISTRY.values()
}


def list_acquisition_builders(*, canonical: bool = False) -> tuple[str, ...]:
    """List named builders separately from concrete acquisition classes."""
    if canonical:
        return tuple(sorted(_ACQUISITION_PUBLIC_BUILDER_NAMES))
    return tuple(sorted(ACQUISITION_BUILDER_REGISTRY))


def get_acquisition_builder_registry_entry(name: str, /) -> AcquisitionBuilderRegistryEntry:
    """Return immutable builder metadata without constructing an acquisition."""
    return ACQUISITION_BUILDER_REGISTRY[_ACQUISITION_PUBLIC_BUILDER_NAMES.get(name, name)]


def get_acquisition_builder(name: str, /) -> Callable[..., AcquisitionFunction]:
    """Resolve the original public builder."""
    try:
        entry = get_acquisition_builder_registry_entry(name)
    except KeyError as error:
        raise KeyError(
            f"Unknown acquisition builder {name!r}. Use list_acquisition_builders()."
        ) from error
    return getattr(import_module(entry.module), entry.name)


T = TypeVar("T")


@cache
def _constructors() -> dict[str, type[AcquisitionFunction]]:
    constructors: dict[str, type[AcquisitionFunction]] = {}
    for prefix, modules in (
        ("botorch.acquisition", _NATIVE_MODULES),
        ("robotorchan.acquisition", _LOCAL_MODULES),
    ):
        for suffix in modules:
            module = import_module(f"{prefix}.{suffix}")
            for name, value in vars(module).items():
                if (
                    name.startswith("_")
                    or name in _BASE_NAMES
                    or not inspect.isclass(value)
                    or not issubclass(value, AcquisitionFunction)
                    or inspect.isabstract(value)
                    or value.__module__ != module.__name__
                    or value.__name__ != name
                ):
                    continue
                if name in constructors and constructors[name] is not value:
                    raise RuntimeError(f"Conflicting acquisition name: {name!r}")
                constructors[name] = value
    missing = ACQUISITION_REGISTRY.keys() - constructors.keys()
    if missing:
        raise RuntimeError(f"Missing registered acquisition constructors: {sorted(missing)}")
    return constructors


def list_acquisitions(*, include_builders: bool = False) -> tuple[str, ...]:
    """List concrete acquisition classes; optionally include registered builders."""
    names = _constructors().keys()
    if include_builders:
        return tuple(sorted(names | _ACQUISITION_PUBLIC_BUILDER_NAMES.keys()))
    return tuple(sorted(names))


def get_acquisition_class(name: str, /) -> type[AcquisitionFunction]:
    """Return the original acquisition class by its exact name."""
    try:
        return _constructors()[name]
    except KeyError as error:
        raise KeyError(
            f"Unknown acquisition {name!r}. Use list_acquisitions() for available names."
        ) from error


def get_acquisition_constructor(name: str, /) -> Callable[..., AcquisitionFunction]:
    """Resolve the original class or builder, retaining its actual signature."""
    if name in ACQUISITION_BUILDER_REGISTRY or name in _ACQUISITION_PUBLIC_BUILDER_NAMES:
        return get_acquisition_builder(name)
    return get_acquisition_class(name)


@overload
def create_acquisition(acquisition: Callable[..., T], /, *args: Any, **kwargs: Any) -> T: ...


@overload
def create_acquisition(acquisition: str, /, *args: Any, **kwargs: Any) -> AcquisitionFunction: ...


def create_acquisition(
    acquisition: str | Callable[..., T], /, *args: Any, **kwargs: Any
) -> AcquisitionFunction | T:
    """Forward arguments to the original class or builder without extra transformations."""
    constructor = (
        get_acquisition_constructor(acquisition) if isinstance(acquisition, str) else acquisition
    )
    if not callable(constructor):
        raise TypeError("acquisition must be a registered name, class or callable")
    return constructor(*args, **kwargs)
