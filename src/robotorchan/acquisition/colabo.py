"""Finite-domain and pathwise approximations of collaborative Bayesian optimization."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from botorch.sampling.pathwise.posterior_samplers import get_matheron_path_model
from botorch.utils.sampling import optimize_posterior_samples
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
    return _optimality_log_weights(
        candidates[indices], maxima, location_log_prior, value_log_prior
    )


def _optimality_log_weights(
    locations: Tensor,
    maxima: Tensor,
    location_log_prior: Callable[[Tensor], Tensor] | None,
    value_log_prior: Callable[[Tensor], Tensor] | None,
) -> Tensor:
    weights = torch.zeros_like(maxima)
    for prior, argument in (
        (location_log_prior, locations),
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
        raise ValueError("Expected finite candidates, scalar model and positive sizes.")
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


class PathwiseColaBOExpectedImprovement(AcquisitionFunction):
    """Joint EI under fixed belief-weighted approximate posterior paths.

    Construct via make_colabo_acquisition. The path model must evaluate
    a matrix of points as (samples, points, 1). No pending fantasies.
    """

    def __init__(
        self,
        model: Model,
        paths: Model,
        optimal_inputs: Tensor,
        optimal_values: Tensor,
        log_weights: Tensor,
        best_f: float | Tensor,
    ) -> None:
        super().__init__(model)
        self.paths = paths
        self.register_buffer("optimal_inputs", optimal_inputs.detach())
        self.register_buffer("optimal_values", optimal_values.detach())
        self.register_buffer("log_weights", log_weights.detach())
        threshold = torch.as_tensor(best_f).to(optimal_values)
        if threshold.numel() != 1 or not torch.isfinite(threshold).all():
            raise ValueError("best_f must be a finite scalar.")
        self.register_buffer("best_f", threshold.detach().reshape(()))

    @property
    def effective_sample_size(self) -> Tensor:
        return self.log_weights.exp().square().sum().reciprocal()

    def forward(self, X: Tensor) -> Tensor:
        if X.ndim < 2 or X.shape[-1] != self.optimal_inputs.shape[-1]:
            raise ValueError("Expected (..., q, d) candidate inputs.")
        if X.ndim == 2:
            X = X.unsqueeze(0)
        values = self.paths(X.reshape(-1, X.shape[-1]))
        expected = (len(self.log_weights), X.numel() // X.shape[-1], 1)
        if values.shape != expected:
            raise ValueError("Unexpected path model output shape.")
        values = values.reshape(len(self.log_weights), *X.shape[:-1])
        improvement = (values.max(dim=-1).values - self.best_f).clamp_min(0)
        return torch.einsum("s,s...->...", self.log_weights.exp(), improvement)


def make_colabo_acquisition(
    model: Model,
    bounds: Tensor,
    *,
    best_f: float | Tensor,
    num_samples: int = 64,
    raw_samples: int = 128,
    num_restarts: int = 8,
    location_log_prior: Callable[[Tensor], Tensor] | None = None,
    value_log_prior: Callable[[Tensor], Tensor] | None = None,
) -> PathwiseColaBOExpectedImprovement:
    """Draw fixed Matheron paths and optimize their individual maxima.

    Supports unbatched scalar GPs with native BoTorch pathwise support
    and continuous box domains. The caller supplies an evaluated model.
    The approximate path extrema and weights are held fixed during
    acquisition optimization. Rebuild after updating the model.
    """
    if (
        bounds.ndim != 2
        or bounds.shape[0] != 2
        or bounds.shape[1] < 1
        or not torch.isfinite(bounds).all()
        or not (bounds[1] > bounds[0]).all()
        or model.num_outputs != 1
        or model.batch_shape != torch.Size()
        or any(type(n) is not int or n < 1 for n in (num_samples, raw_samples, num_restarts))
        or num_restarts > raw_samples
    ):
        raise ValueError("Expected unbatched scalar model, box bounds and positive sample sizes.")
    paths = get_matheron_path_model(
        model=model, sample_shape=torch.Size([num_samples]), ensemble_as_batch=True
    )
    locations, maxima = optimize_posterior_samples(
        paths=paths, bounds=bounds, raw_samples=raw_samples, num_restarts=num_restarts
    )
    maxima = maxima.reshape(-1)
    if (
        locations.shape != (num_samples, bounds.shape[-1])
        or maxima.shape != (num_samples,)
        or not torch.isfinite(locations).all()
        or not torch.isfinite(maxima).all()
    ):
        raise ValueError("Unexpected or nonfinite path optima.")
    weights = _optimality_log_weights(locations, maxima, location_log_prior, value_log_prior)
    return PathwiseColaBOExpectedImprovement(model, paths, locations, maxima, weights, best_f)
