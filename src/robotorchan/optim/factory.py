"""Configure existing optimizer entry points without changing their contracts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from inspect import signature
from typing import Any

from robotorchan.optim.backends.botorch import (
    optimize_acqf_botorch,
    optimize_acqf_mixed_botorch,
)
from robotorchan.optim.backends.cmaes import optimize_acqf_cmaes
from robotorchan.optim.backends.differential_evolution import optimize_acqf_de
from robotorchan.optim.backends.genetic_algorithm import optimize_acqf_ga
from robotorchan.optim.backends.hybrid import optimize_acqf_hybrid
from robotorchan.optim.backends.mixed_cmaes import optimize_acqf_mixed_cmaes
from robotorchan.optim.backends.mixed_genetic_algorithm import optimize_acqf_mixed_ga
from robotorchan.optim.backends.nsga2 import optimize_vector_nsga2, optimize_vector_nsga2_mixed
from robotorchan.optim.backends.pso import optimize_acqf_pso
from robotorchan.optim.backends.sampling import optimize_acqf_sampling
from robotorchan.optim.backends.torch import optimize_acqf_torch
from robotorchan.optim.capabilities import OPTIMIZER_CAPABILITIES
from robotorchan.optim.contextual import ContextualOptimizer
from robotorchan.optim.decoupled import optimize_acqf_decoupled
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.optim.one_shot.mixed import optimize_mixed_one_shot_acqf
from robotorchan.optim.safety.selection import optimize_safe_acqf

# Dedicated APIs retain their actual names and signatures. They are not
# additional scalar dispatcher names or duplicate capability descriptors.
_SPECIALISTS = {
    function.__name__: function
    for function in (
        optimize_acqf_botorch,
        optimize_acqf_decoupled,
        optimize_acqf_mixed_botorch,
        optimize_acqf_cmaes,
        optimize_acqf_de,
        optimize_acqf_ga,
        optimize_acqf_hybrid,
        optimize_acqf_mixed_cmaes,
        optimize_acqf_mixed_ga,
        optimize_acqf_pso,
        optimize_acqf_sampling,
        optimize_acqf_torch,
        optimize_vector_nsga2,
        optimize_vector_nsga2_mixed,
        optimize_mixed_one_shot_acqf,
        optimize_safe_acqf,
        ContextualOptimizer,
    )
}


# Workflow-dependent specialists are resolved only after package initialization.
# Keep original signatures and avoid importing workflow through the optimizer facade.


@dataclass(frozen=True, slots=True)
class TemporalOptimizerRegistryEntry:
    """Argument-dependent contract for a dedicated temporal optimizer."""

    name: str
    module: str
    input_contract: str
    output_contract: str
    max_q: int | None
    limitations: tuple[str, ...]


_TEMPORAL_OPTIMIZERS = {
    entry.name: entry
    for entry in (
        TemporalOptimizerRegistryEntry(
            "optimize_acqf_at_time",
            "robotorchan.optim.dynamic",
            "acquisition, full-input bounds, decision and target times",
            "candidate batch and acquisition value",
            None,
            (
                "fixed time and context; validate backend and mixed assignments",
                "no one-shot acquisitions",
            ),
        ),
        TemporalOptimizerRegistryEntry(
            "optimize_temporal_alternating",
            "robotorchan.optim.temporal_mixed",
            "acquisition, feasible full-input restarts, mixed variable space",
            "SearchResult with improvement histories",
            1,
            ("continuous and discrete decisions required", "local derivative-free search"),
        ),
        TemporalOptimizerRegistryEntry(
            "optimize_temporal_decoupled",
            "robotorchan.optim.temporal_decoupled",
            "masked acquisition, bounds, evaluation masks, output costs and budget",
            "candidate batch, selected mask, ranking score and predicted cost",
            None,
            (
                "shared fidelity per batch",
                "budget is checked but not charged",
                "deadline-aware acquisitions need a derivative-free backend",
            ),
        ),
        TemporalOptimizerRegistryEntry(
            "optimize_temporal_discrete",
            "robotorchan.optim.temporal_combinatorial",
            "acquisition, decision-only pool, full-input bounds and clocks",
            "candidate batch and acquisition value",
            None,
            (
                "ordered distinct batches within permutation budget",
                "caller supplies known evaluation and pending history",
                "no one-shot acquisitions",
            ),
        ),
        TemporalOptimizerRegistryEntry(
            "optimize_temporal_hamming",
            "robotorchan.optim.temporal_combinatorial",
            "acquisition, decision-only restarts and discrete decision space",
            "SearchResult in full model coordinates",
            1,
            ("local search", "caller supplies known evaluation and pending history"),
        ),
        TemporalOptimizerRegistryEntry(
            "optimize_temporal_mixed_fidelity",
            "robotorchan.optim.temporal_mixed_fidelity",
            "masked acquisition, bounds, masks, fidelity levels and budget",
            "candidate batch, paid mask, ranking score and reservation cost",
            None,
            (
                "row-specific fidelity; finite ordered assignments",
                "fixed or scenario costs; no ledger charge",
                "no one-shot acquisitions",
            ),
        ),
        TemporalOptimizerRegistryEntry(
            "optimize_temporal_output_fidelity",
            "robotorchan.optim.temporal_output_fidelity",
            "masked acquisition, shared design bounds, masks, fidelity levels and budget",
            "shared designs, paid masks, output fidelities, score and reservation cost",
            None,
            (
                "output-specific fidelities; unselected outputs have NaN fidelity",
                "constraints apply to expanded rows; no interpoint constraints",
                "fixed or scenario costs; no ledger charge; no one-shot acquisitions",
            ),
        ),
        TemporalOptimizerRegistryEntry(
            "optimize_temporal_safe_acqf",
            "robotorchan.optim.safety.temporal",
            "acquisition, safety model, bounds and continuous safety constraints",
            "candidate batch and acquisition value",
            None,
            (
                "finite Sobol screening; no safety guarantee under arbitrary drift",
                "scenario utility aggregation is the caller's responsibility",
            ),
        ),
    )
}


def get_temporal_optimizer_registry_entry(name: str, /) -> TemporalOptimizerRegistryEntry:
    """Inspect a dedicated optimizer contract without constructing it."""
    return _TEMPORAL_OPTIMIZERS[name]


def list_temporal_optimizers() -> tuple[str, ...]:
    """List dedicated temporal optimizers, excluding model-driven proposals."""
    return tuple(sorted(_TEMPORAL_OPTIMIZERS))


# Model-driven proposals deliberately stay outside acquisition-only optimizers.
# Their return types and state arguments must not be coerced to SearchResult.
@dataclass(frozen=True, slots=True)
class ModelProposalRegistryEntry:
    """Native model-driven search contract, not an acquisition optimizer capability."""

    name: str
    module: str
    input_contract: str
    output_contract: str
    state_contract: str
    limitations: tuple[str, ...]


_MODEL_PROPOSALS = {
    entry.name: entry
    for entry in (
        ModelProposalRegistryEntry(
            name="select_dynamic_thompson_candidates",
            module="robotorchan.optim.dynamic_sampling",
            input_contract="scalar joint posterior, full-input same-time candidate pool",
            output_contract="distinct candidates tensor of shape q by d",
            state_contract="caller manages available observations and RNG",
            limitations=(
                "pointwise constraints only; no nonlinear equalities",
                "caller validates discrete pool",
            ),
        ),
        ModelProposalRegistryEntry(
            name="propose_dynamic_multi_region",
            module="robotorchan.optim.trust_region.dynamic_multi_search",
            input_contract="scalar model, DynamicMultiRegionState and full-input bounds",
            output_contract="DynamicRegionProposal including geometry and frozen reference",
            state_contract="caller reserves proposals and completes them in arrival order",
            limitations=(
                "whole region-local batches, not original pointwise TuRBO-m",
                "pointwise constraints only; continuous decision dimension required",
                "optional acquisition factory must share utility scale across regions",
            ),
        ),
    )
}


def get_model_proposal_registry_entry(name: str, /) -> ModelProposalRegistryEntry:
    """Inspect immutable metadata without importing or executing the proposal."""
    return _MODEL_PROPOSALS[name]


def list_model_proposals() -> tuple[str, ...]:
    """List model-driven candidate generators, separate from scalar optimizers."""
    return tuple(sorted(_MODEL_PROPOSALS))


def create_model_proposal(name: str, /, **kwargs: Any) -> Callable[..., Any]:
    """Configure a native model-driven proposal without altering state or outputs."""
    if name not in _MODEL_PROPOSALS:
        raise ValueError(f"Unknown model proposal {name!r}. Use list_model_proposals().")
    entry = get_model_proposal_registry_entry(name)
    function = getattr(import_module(entry.module), name)
    signature(function).bind_partial(**kwargs)
    return partial(function, **kwargs)


def list_optimizers() -> tuple[str, ...]:
    """List scalar dispatcher names and dedicated optimizer entry points."""
    names = OPTIMIZER_CAPABILITIES.keys() | _SPECIALISTS.keys() | _TEMPORAL_OPTIMIZERS.keys()
    return tuple(sorted(names))


def create_optimizer(optimizer: str | Callable[..., Any], /, **kwargs: Any) -> Callable[..., Any]:
    """Bind defaults to an existing optimizer without running optimization.

    Scalar names use the existing dispatcher, including its mixed-domain
    selection and validation. Dedicated names and custom callables retain
    their own signatures and return types. Call-time keywords override defaults.
    ContextualOptimizer returns its instance when the configured callable is called.
    """
    if isinstance(optimizer, str):
        if optimizer in _SPECIALISTS:
            function = _SPECIALISTS[optimizer]
        elif optimizer in _TEMPORAL_OPTIMIZERS:
            entry = get_temporal_optimizer_registry_entry(optimizer)
            function = getattr(import_module(entry.module), optimizer)
        elif optimizer.lower() in OPTIMIZER_CAPABILITIES:
            function = optimize_acqf
            if "optimizer" in kwargs:
                raise TypeError("Pass the dispatcher optimizer name only once.")
            kwargs = {"optimizer": optimizer.lower(), **kwargs}
        else:
            raise ValueError(f"Unknown optimizer {optimizer!r}. Use list_optimizers().")
    elif callable(optimizer):
        function = optimizer
    else:
        raise TypeError("optimizer must be a name or callable")
    # Validate known keyword names now, leaving required runtime inputs unbound.
    signature(function).bind_partial(**kwargs)
    return partial(function, **kwargs)
