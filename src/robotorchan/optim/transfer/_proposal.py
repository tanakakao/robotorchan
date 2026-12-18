"""Shared validation and native BoTorch search for transfer proposals."""

from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from botorch.optim import optimize_acqf, optimize_acqf_mixed
from torch import Tensor


def validate_target_proposal(
    target_x: Tensor,
    target_y: Tensor,
    bounds: Tensor,
    *,
    min_observations: int,
    q: int,
    batch_strategy: str,
    mc_samples: int,
    raw_samples: int,
    num_restarts: int,
) -> int:
    """Validate common input and search contracts before fitting any target GP."""
    if target_x.ndim != 2 or target_x.shape[0] < min_observations:
        raise ValueError(f"target_x must have shape (n, d) with n >= {min_observations}")
    n, d = target_x.shape
    if target_y.shape not in ((n,), (n, 1)):
        raise ValueError("target_y must have shape (n,) or (n, 1)")
    if bounds.shape != (2, d) or not bool((bounds[0] < bounds[1]).all()):
        raise ValueError("bounds must have shape (2, d) with increasing limits")
    if not bool(torch.isfinite(target_x).all() and torch.isfinite(target_y).all()):
        raise ValueError("target observations must be finite")
    if not bool(torch.isfinite(bounds).all()):
        raise ValueError("bounds must be finite")
    if not bool(((target_x >= bounds[0]) & (target_x <= bounds[1])).all()):
        raise ValueError("target_x must lie within bounds")
    if batch_strategy not in ("sequential", "joint"):
        raise ValueError("batch_strategy must be 'sequential' or 'joint'")
    if type(mc_samples) is not int or mc_samples < 1:
        raise ValueError("mc_samples must be positive")
    if type(q) is not int or q < 1:
        raise ValueError("q must be positive")
    if any(type(count) is not int or count < 1 for count in (raw_samples, num_restarts)):
        raise ValueError("raw_samples and num_restarts must be positive")
    return n


def optimize_transfer_acquisition(
    acquisition: AcquisitionFunction,
    bounds: Tensor,
    *,
    q: int,
    raw_samples: int,
    num_restarts: int,
    fixed_features_list: list[dict[int, float]] | None,
) -> Tensor:
    """Dispatch to native continuous or mixed BoTorch optimization."""
    if fixed_features_list is None:
        candidate, _ = optimize_acqf(
            acquisition,
            bounds=bounds,
            q=q,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
        )
    else:
        candidate, _ = optimize_acqf_mixed(
            acquisition,
            bounds=bounds,
            q=q,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            fixed_features_list=fixed_features_list,
        )
    return candidate


def greedy_transfer_candidates(
    target_model: Model,
    incumbent: float,
    make_acquisition: Callable[[Model, float], AcquisitionFunction],
    bounds: Tensor,
    *,
    maximize: bool,
    q: int,
    raw_samples: int,
    num_restarts: int,
    seed: int,
    fixed_features_list: list[dict[int, float]] | None,
) -> Tensor:
    """Greedily propose points with fixed weights and posterior-mean fantasies."""
    candidates = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for _ in range(q):
            acquisition = make_acquisition(target_model, incumbent)
            candidate = optimize_transfer_acquisition(
                acquisition,
                bounds,
                q=1,
                raw_samples=raw_samples,
                num_restarts=num_restarts,
                fixed_features_list=fixed_features_list,
            )
            candidates.append(candidate.detach())
            if len(candidates) == q:
                break
            with torch.no_grad():
                fantasy = target_model.posterior(candidate).mean.detach()
            target_model = target_model.condition_on_observations(X=candidate, Y=fantasy)
            fantasy_value = fantasy.item()
            incumbent = max(incumbent, fantasy_value) if maximize else min(incumbent, fantasy_value)
    return torch.cat(candidates, dim=0)
