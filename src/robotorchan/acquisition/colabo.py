"""Finite-domain approximation of collaborative Bayesian optimization."""

from collections.abc import Callable

import torch
from torch import Tensor


def colabo_log_weights(
    paths: Tensor,
    candidates: Tensor,
    *,
    location_log_prior: Callable[[Tensor], Tensor] | None = None,
    value_log_prior: Callable[[Tensor], Tensor] | None = None,
) -> Tensor:
    """Normalize beliefs on the maximizer and maximum of joint posterior draws.

    Paths have shape (samples, points), candidates (points, d).
    The finite candidate set defines the entire approximated domain.
    Beliefs are log weights, not likelihoods of additional GP observations.
    """
    if (
        paths.ndim != 2
        or candidates.ndim != 2
        or paths.shape[1] != len(candidates)
        or min(paths.shape) < 1
        or not torch.isfinite(paths).all()
        or not torch.isfinite(candidates).all()
    ):
        raise ValueError("Expected finite joint paths on a nonempty candidate set.")
    maxima, indices = paths.max(dim=-1)
    weights = torch.zeros_like(maxima)
    for prior, argument in (
        (location_log_prior, candidates[indices]),
        (value_log_prior, maxima),
    ):
        if prior is not None:
            term = prior(argument)
            if term.shape != maxima.shape or torch.isnan(term).any() or torch.isposinf(term).any():
                raise ValueError("Beliefs must return one finite or negative infinite log weight.")
            weights = weights + term
    if not torch.isfinite(weights).any():
        raise ValueError("No posterior paths satisfy the supplied beliefs.")
    return weights - torch.logsumexp(weights, dim=0)


def colabo_expected_improvement(
    paths: Tensor,
    log_weights: Tensor,
    *,
    best_f: float | Tensor,
) -> Tensor:
    """Evaluate weighted marginal EI over the same finite domain."""
    if paths.ndim != 2 or log_weights.shape != paths.shape[:1]:
        raise ValueError("Expected one log weight per joint posterior path.")
    if not torch.isfinite(paths).all() or not torch.isfinite(log_weights).any():
        raise ValueError("Expected finite paths and at least one finite log weight.")
    if torch.isnan(log_weights).any() or torch.isposinf(log_weights).any():
        raise ValueError("Invalid log weights.")
    threshold = torch.as_tensor(best_f).to(paths)
    if threshold.numel() != 1 or not torch.isfinite(threshold).all():
        raise ValueError("best_f must be a finite scalar.")
    return (log_weights.softmax(dim=0)[:, None] * (paths - threshold).clamp_min(0)).sum(dim=0)
