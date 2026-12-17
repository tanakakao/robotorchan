"""Sampling baselines for acquisition-function optimization."""

from __future__ import annotations

from numbers import Integral

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor
from torch.quasirandom import SobolEngine

from robotorchan.optim.backend_support.runtime import make_generator, validate_bounds
from robotorchan.optim.constraints.contracts import (
    CandidateConstraints,
    LinearConstraint,
    NonlinearConstraint,
    resolve_candidate_constraints,
)
from robotorchan.optim.constraints.evaluation import candidate_is_feasible
from robotorchan.optim.constraints.validation import (
    validate_candidate_constraints,
    validate_mixed_constraint_dimensions,
)
from robotorchan.optim.domains.variable_space import MixedVariableSpace


def sample_candidate_batches(
    bounds: Tensor,
    num_samples: int,
    q: int,
    *,
    method: str = "sobol",
    seed: int | None = None,
) -> Tensor:
    """Draw continuous candidate q-batches using the requested sampling method."""
    validate_bounds(bounds)
    if isinstance(q, bool) or not isinstance(q, Integral) or q < 1:
        raise ValueError("q must be at least 1 and integer-valued.")
    if isinstance(num_samples, bool) or not isinstance(num_samples, Integral) or num_samples < 1:
        raise ValueError("num_samples must be at least 1 and integer-valued.")
    method = method.lower()
    if method == "sobol":
        return _draw_sobol(bounds, num_samples, q, seed)
    if method == "random":
        return _draw_random(bounds, num_samples, q, seed)
    raise ValueError("method must be either 'random' or 'sobol'.")


def sample_mixed_candidate_batches(
    variable_space: MixedVariableSpace,
    num_samples: int,
    q: int = 1,
    *,
    seed: int | None = None,
) -> Tensor:
    """Draw legal mixed-variable Sobol batches using shared sampling semantics."""
    samples = sample_candidate_batches(variable_space.bounds, num_samples, q, seed=seed)
    return _apply_mixed_sobol_semantics(samples, variable_space)


def select_best_sampled_batch(
    acq_function: AcquisitionFunction,
    samples: Tensor,
    *,
    batch_limit: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return the highest-valued candidate batch from precomputed samples.

    An explicit batch_limit splits only the outer candidate batch axis.
    Use it with acquisitions whose scores are independent across that axis.
    Stochastic or batch-dependent acquisitions can differ from a single call.

    Negative infinity is valid for zero log utility; NaN and positive
    infinity are rejected rather than silently winning the argmax.
    """
    if samples.ndim != 3 or not samples.numel():
        raise ValueError("samples must have nonempty shape [num_samples, q, d].")
    if not samples.is_floating_point() or not torch.isfinite(samples).all():
        raise ValueError("samples must contain finite floating-point candidates.")
    _validate_batch_limit(batch_limit)
    chunks = (
        (samples,)
        if batch_limit is None or batch_limit >= samples.shape[0]
        else samples.split(batch_limit, dim=0)
    )
    scores_by_chunk = []
    with torch.no_grad():
        for chunk in chunks:
            values = acq_function(chunk)
            if values.numel() != chunk.shape[0]:
                raise ValueError(
                    "Sampling optimization requires one scalar value per sampled q-batch."
                )
            scores_by_chunk.append(values.reshape(chunk.shape[0]))
        scores = scores_by_chunk[0] if len(scores_by_chunk) == 1 else torch.cat(scores_by_chunk)
    if torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise FloatingPointError("Sampling acquisition values contain NaN or positive infinity.")
    selected = scores.argmax()
    # A scalar index returns a view and can keep the entire pool alive.
    return samples[selected].clone(), scores[selected].clone()


def _validate_batch_limit(batch_limit: int | None) -> None:
    if batch_limit is not None and (
        isinstance(batch_limit, bool) or not isinstance(batch_limit, Integral) or batch_limit < 1
    ):
        raise ValueError("batch_limit must be a positive integer or None.")


def optimize_acqf_sampling(
    acq_function: AcquisitionFunction,
    bounds: Tensor,
    q: int,
    *,
    num_samples: int = 4096,
    batch_limit: int | None = None,
    method: str = "sobol",
    seed: int | None = None,
    variable_space: MixedVariableSpace | None = None,
    fixed_features: dict[int, float | Tensor] | None = None,
    constraints: CandidateConstraints | None = None,
    inequality_constraints: tuple[LinearConstraint, ...] | None = None,
    equality_constraints: tuple[LinearConstraint, ...] | None = None,
    nonlinear_inequality_constraints: tuple[NonlinearConstraint, ...] | None = None,
    nonlinear_equality_constraints: tuple[NonlinearConstraint, ...] | None = None,
    nonlinear_equality_tolerance: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Return the best acquisition-valued q-batch from sampled candidates.

    batch_limit optionally bounds acquisition evaluation batches, not the
    candidate pool or constraint-screening memory. By default evaluate once.
    """
    _validate_batch_limit(batch_limit)
    validate_bounds(bounds)
    if isinstance(q, bool) or not isinstance(q, Integral) or q < 1:
        raise ValueError("q must be at least 1 and integer-valued.")
    if isinstance(num_samples, bool) or not isinstance(num_samples, Integral) or num_samples < 1:
        raise ValueError("num_samples must be at least 1 and integer-valued.")
    method = method.lower()
    if method not in {"random", "sobol"}:
        raise ValueError("method must be either 'random' or 'sobol'.")

    if variable_space is not None:
        if not variable_space.matches_bounds(bounds):
            raise ValueError("variable_space bounds must match bounds.")
        variable_space.validate_fixed_features(fixed_features)

    candidate_constraints = resolve_candidate_constraints(
        constraints,
        inequality_constraints=inequality_constraints,
        equality_constraints=equality_constraints,
        nonlinear_inequality_constraints=nonlinear_inequality_constraints,
        nonlinear_equality_constraints=nonlinear_equality_constraints,
        nonlinear_equality_tolerance=nonlinear_equality_tolerance,
    )
    validate_candidate_constraints(candidate_constraints, bounds=bounds, q=q)
    validate_mixed_constraint_dimensions(
        candidate_constraints,
        variable_space,
    )

    samples = sample_candidate_batches(
        bounds,
        num_samples,
        q,
        method=method,
        seed=seed,
    )
    if variable_space is not None and method == "sobol":
        samples = _apply_mixed_sobol_semantics(samples, variable_space)
    elif variable_space is not None:
        samples = _apply_mixed_random_semantics(samples, variable_space, seed)
    samples = _apply_fixed_features(samples, fixed_features, bounds)

    if candidate_constraints.has_constraints:
        feasible = candidate_is_feasible(samples, candidate_constraints)
        if not bool(feasible.any()):
            raise ValueError("Sampling found no feasible candidate among the sampled batches.")
        samples = samples[feasible]

    return select_best_sampled_batch(acq_function, samples, batch_limit=batch_limit)


def _draw_random(bounds: Tensor, num_samples: int, q: int, seed: int | None) -> Tensor:
    generator = make_generator(bounds, seed)
    unit = torch.rand(
        num_samples,
        q,
        bounds.shape[-1],
        dtype=bounds.dtype,
        device=bounds.device,
        generator=generator,
    )
    return bounds[0] + (bounds[1] - bounds[0]) * unit


def _draw_sobol(bounds: Tensor, num_samples: int, q: int, seed: int | None) -> Tensor:
    dimension = q * bounds.shape[-1]
    engine = SobolEngine(dimension=dimension, scramble=True, seed=seed)
    unit = engine.draw(num_samples, dtype=bounds.dtype).to(device=bounds.device)
    unit = unit.reshape(num_samples, q, bounds.shape[-1])
    return bounds[0] + (bounds[1] - bounds[0]) * unit


def _apply_mixed_random_semantics(
    samples: Tensor,
    variable_space: MixedVariableSpace,
    seed: int | None,
) -> Tensor:
    """Draw integer and categorical coordinates uniformly from their legal sets."""
    generator = make_generator(variable_space.bounds, seed)
    for dim in variable_space.integer_dims:
        lower = int(torch.ceil(variable_space.bounds[0, dim]).item())
        upper = int(torch.floor(variable_space.bounds[1, dim]).item())
        samples[..., dim] = torch.randint(
            lower,
            upper + 1,
            samples.shape[:-1],
            device=samples.device,
            generator=generator,
        ).to(dtype=samples.dtype)
    for dim in variable_space.categorical_dims:
        values = torch.as_tensor(
            variable_space.categorical_values[dim],
            dtype=samples.dtype,
            device=samples.device,
        )
        indices = torch.randint(
            0,
            values.numel(),
            samples.shape[:-1],
            device=samples.device,
            generator=generator,
        )
        samples[..., dim] = values[indices]
    return samples


def _apply_fixed_features(
    samples: Tensor,
    fixed_features: dict[int, float | Tensor] | None,
    bounds: Tensor,
) -> Tensor:
    if not fixed_features:
        return samples
    for dim, value in fixed_features.items():
        if isinstance(dim, bool) or not isinstance(dim, Integral):
            raise ValueError("fixed_features dimensions must be integers.")
        if dim < 0 or dim >= samples.shape[-1]:
            raise ValueError(f"fixed_features dimension {dim} is out of range.")
        resolved = torch.as_tensor(value, dtype=samples.dtype, device=samples.device)
        if resolved.numel() == 1:
            resolved = resolved.reshape(())
        elif resolved.shape != (samples.shape[-2],):
            raise ValueError("Fixed feature values must be scalar or have shape (q,).")
        if (
            not torch.isfinite(resolved).all()
            or ((resolved < bounds[0, dim]) | (resolved > bounds[1, dim])).any()
        ):
            raise ValueError(f"fixed_features[{dim}] must be finite and within bounds.")
        samples[..., dim] = resolved
    return samples


def _apply_mixed_sobol_semantics(
    samples: Tensor,
    variable_space: MixedVariableSpace,
) -> Tensor:
    """Map Sobol coordinates monotonically onto finite structured domains.

    Equal-width inverse-CDF bins preserve the stratification of each Sobol
    coordinate without treating categorical values as an interpolated metric.
    """
    for dim in variable_space.integer_dims:
        lower = int(torch.ceil(variable_space.bounds[0, dim]).item())
        upper = int(torch.floor(variable_space.bounds[1, dim]).item())
        count = upper - lower + 1
        unit = (samples[..., dim] - variable_space.bounds[0, dim]) / (
            variable_space.bounds[1, dim] - variable_space.bounds[0, dim]
        )
        indices = torch.floor(unit * count).clamp(max=count - 1).to(dtype=torch.long)
        samples[..., dim] = (indices + lower).to(dtype=samples.dtype)
    for dim in variable_space.categorical_dims:
        values = torch.as_tensor(
            variable_space.categorical_values[dim],
            dtype=samples.dtype,
            device=samples.device,
        )
        unit = (samples[..., dim] - variable_space.bounds[0, dim]) / (
            variable_space.bounds[1, dim] - variable_space.bounds[0, dim]
        )
        indices = torch.floor(unit * values.numel()).clamp(max=values.numel() - 1)
        samples[..., dim] = values[indices.to(dtype=torch.long)]
    return samples
