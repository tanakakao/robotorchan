"""Sequential q=1 candidate proposal with a transfer acquisition function."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.fit import fit_gpytorch_mll
from botorch.models import MixedSingleTaskGP, SingleTaskGP
from botorch.models.model import Model
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch import Tensor

from robotorchan.optim.domains.variable_space import resolve_categorical_assignments
from robotorchan.optim.transfer._proposal import (
    greedy_transfer_candidates,
    optimize_transfer_acquisition,
    validate_target_proposal,
)
from robotorchan.optim.transfer.taf import TransferAcquisitionFunction
from robotorchan.optim.transfer.taf_joint import qTransferAcquisitionFunction


def propose_taf_candidate(
    source_models: Sequence[Model],
    target_x: Tensor,
    target_y: Tensor,
    bounds: Tensor,
    weights: Tensor,
    *,
    maximize: bool = True,
    raw_samples: int = 128,
    num_restarts: int = 8,
    seed: int = 0,
    q: int = 1,
    batch_strategy: str = "sequential",
    mc_samples: int = 128,
    cat_dims: list[int] | None = None,
    fixed_features_list: list[dict[int, float]] | None = None,
    categorical_values: Mapping[int, Sequence[float]] | None = None,
) -> Tensor:
    """Fit the target GP and propose one candidate using weighted TAF.

    The supplied weights are fixed during this proposal and must have one
    entry per source model plus one for the target model. Evaluate the
    candidate externally, append the observation, and call again for
    sequential BO. Mixed inputs accept categorical_values or explicit
    cat_dims and fixed_features_list.
    For sequential q>1, greedily condition on posterior-mean fantasies after each
    proposal, keeping source weights fixed. Scalar output only.
    """
    n = validate_target_proposal(
        target_x,
        target_y,
        bounds,
        min_observations=2,
        q=q,
        batch_strategy=batch_strategy,
        mc_samples=mc_samples,
        raw_samples=raw_samples,
        num_restarts=num_restarts,
    )

    cat_dims, fixed_features_list = resolve_categorical_assignments(
        bounds,
        categorical_values=categorical_values,
        cat_dims=cat_dims,
        fixed_features_list=fixed_features_list,
        observations=target_x,
    )

    y = target_y.reshape(n, 1)
    target_model = (
        MixedSingleTaskGP(target_x, y, cat_dims=cat_dims)
        if cat_dims is not None
        else SingleTaskGP(target_x, y)
    )
    fit_gpytorch_mll(ExactMarginalLogLikelihood(target_model.likelihood, target_model))
    target_model.eval()
    incumbent = y.max().item() if maximize else y.min().item()

    if batch_strategy == "joint" and q > 1:
        acquisition = qTransferAcquisitionFunction(
            source_models,
            target_model,
            weights,
            best_f=incumbent,
            maximize=maximize,
            mc_samples=mc_samples,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            candidate = optimize_transfer_acquisition(
                acquisition,
                bounds,
                q=q,
                num_restarts=num_restarts,
                raw_samples=raw_samples,
                fixed_features_list=fixed_features_list,
            )
        return candidate.detach()

    def make_acquisition(model: Model, best_f: float) -> AcquisitionFunction:
        return TransferAcquisitionFunction(
            source_models, model, weights, best_f=best_f, maximize=maximize
        )

    candidates = greedy_transfer_candidates(
        target_model,
        incumbent,
        make_acquisition,
        bounds,
        maximize=maximize,
        q=q,
        raw_samples=raw_samples,
        num_restarts=num_restarts,
        seed=seed,
        fixed_features_list=fixed_features_list,
    )
    return candidates
