"""Native acquisition construction for time-varying scalar objectives."""

import math
from typing import Literal

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.analytic import LogExpectedImprovement, UpperConfidenceBound
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.monte_carlo import qUpperConfidenceBound
from botorch.acquisition.objective import GenericMCObjective
from botorch.models.model import Model
from botorch.sampling.base import MCSampler
from torch import Tensor


def dynamic_reference_value(
    model: Model,
    reference_X: Tensor,
    *,
    maximize: bool = True,
) -> Tensor:
    """Best posterior mean over reference designs at the target time.

    This is a plug-in threshold, not an observed incumbent or a posterior
    sample of the optimum. Supply feasible reference designs explicitly.
    """
    if reference_X.ndim != 2 or not len(reference_X):
        raise ValueError("Expected a nonempty reference design matrix")
    if not reference_X.is_floating_point() or not torch.isfinite(reference_X).all():
        raise ValueError("Reference designs must be finite floating-point values")
    with torch.no_grad():
        mean = model.posterior(reference_X).mean
    if mean.shape != (len(reference_X), 1) or not torch.isfinite(mean).all():
        raise ValueError("Expected a finite unbatched scalar posterior")
    return mean.max() if maximize else mean.min()


def make_dynamic_acquisition(
    model: Model,
    *,
    method: Literal["ucb", "ei"] = "ucb",
    q: int = 1,
    beta: float = 2.0,
    best_f: float | Tensor | None = None,
    reference_X: Tensor | None = None,
    maximize: bool = True,
    sampler: MCSampler | None = None,
) -> AcquisitionFunction:
    """Construct native analytic or MC acquisitions on a time-aware model.

    EI uses an explicit threshold or a same-target-time reference set.
    Batch EI and UCB use native joint posterior samples. Analytic EI is
    returned in log space, as is batch EI. For minimization, native MC
    scalarization negates samples, and the reference is negated as well.
    """
    if type(q) is not int or q < 1 or model.num_outputs != 1:
        raise ValueError("Expected positive q and a scalar-output model")
    if method not in ("ucb", "ei"):
        raise ValueError("Unknown dynamic acquisition method")
    if method == "ucb":
        if not math.isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and nonnegative")
        if best_f is not None or reference_X is not None:
            raise ValueError("UCB does not use an improvement threshold")
        if q == 1:
            return UpperConfidenceBound(model, beta=beta, maximize=maximize)
    else:
        if (best_f is None) == (reference_X is None):
            raise ValueError("EI requires exactly one threshold or reference set")
        if reference_X is not None:
            best_f = dynamic_reference_value(model, reference_X, maximize=maximize)
        if (
            torch.as_tensor(best_f).numel() != 1
            or not torch.isfinite(torch.as_tensor(best_f)).all()
        ):
            raise ValueError("EI threshold must be a finite scalar")
        if q == 1:
            return LogExpectedImprovement(model, best_f=best_f, maximize=maximize)
    objective = None if maximize else GenericMCObjective(lambda samples, X=None: -samples[..., 0])
    if method == "ucb":
        return qUpperConfidenceBound(model, beta=beta, sampler=sampler, objective=objective)
    threshold = best_f if maximize else -best_f
    return qLogExpectedImprovement(model, best_f=threshold, sampler=sampler, objective=objective)
