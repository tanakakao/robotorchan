"""Finite-domain approximation of collaborative Bayesian optimization."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from botorch.models.model import Model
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


@dataclass(frozen=True)
class ColaBOResult:
    """Finite-domain posterior weighting and greedy batch selection."""

    candidates: Tensor
    indices: Tensor
    marginal_ei: Tensor
    batch_ei: Tensor
    log_weights: Tensor
    effective_sample_size: Tensor


@torch.no_grad()
def select_colabo_candidates(
    model: Model,
    candidates: Tensor,
    *,
    best_f: float | Tensor,
    q: int = 1,
    num_samples: int = 256,
    location_log_prior: Callable[[Tensor], Tensor] | None = None,
    value_log_prior: Callable[[Tensor], Tensor] | None = None,
    seed: int | None = None,
    eligible: Tensor | None = None,
) -> ColaBOResult:
    """Select a batch by greedy joint EI on belief-weighted posterior draws.

    All rows define the finite domain for computing the sampled optima.
    The optional eligibility mask only restricts selection (e.g. exclude
    evaluated or pending points), not the domain of the optimality belief.
    The same joint draws and normalized weights are used throughout.
    """
    if (
        candidates.ndim != 2
        or not candidates.is_floating_point()
        or not torch.isfinite(candidates).all()
        or type(q) is not int
        or not 1 <= q <= len(candidates)
        or type(num_samples) is not int
        or num_samples < 1
        or model.num_outputs != 1
    ):
        raise ValueError("Expected finite candidates, scalar model and positive sample/batch sizes.")
    if eligible is None:
        eligible = torch.ones(len(candidates), dtype=torch.bool, device=candidates.device)
    if (
        eligible.shape != (len(candidates),)
        or eligible.dtype != torch.bool
        or eligible.device != candidates.device
        or eligible.sum() < q
    ):
        raise ValueError("Eligibility mask must allow at least q candidates.")
    if seed is None:
        paths = model.posterior(candidates).rsample(torch.Size([num_samples]))
    else:
        devices = [candidates.device] if candidates.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            paths = model.posterior(candidates).rsample(torch.Size([num_samples]))
    if paths.shape != (num_samples, len(candidates), 1):
        raise ValueError("Expected an unbatched scalar joint posterior.")
    paths = paths.squeeze(-1)
    log_weights = colabo_log_weights(
        paths,
        candidates,
        location_log_prior=location_log_prior,
        value_log_prior=value_log_prior,
    )
    marginal = colabo_expected_improvement(paths, log_weights, best_f=best_f)
    weights = log_weights.exp()
    improvements = (paths - torch.as_tensor(best_f).to(paths)).clamp_min(0)
    current = torch.zeros_like(weights)
    available = eligible.clone()
    selected = []
    for _ in range(q):
        scores = (weights[:, None] * torch.maximum(current[:, None], improvements)).sum(dim=0)
        index = scores.masked_fill(~available, -torch.inf).argmax()
        selected.append(index)
        available[index] = False
        current = torch.maximum(current, improvements[:, index])
    indices = torch.stack(selected)
    return ColaBOResult(
        candidates=candidates[indices],
        indices=indices,
        marginal_ei=marginal,
        batch_ei=(weights * current).sum(),
        log_weights=log_weights,
        effective_sample_size=weights.square().sum().reciprocal(),
    )
