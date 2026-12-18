"""Sequential conditioning of a scalar physical residual GP."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from botorch.models.gp_regression import SingleTaskGP
from torch import Tensor


@dataclass(frozen=True)
class OnlineDiscrepancyResult:
    """Predictions before each observation and the final conditioned model."""

    mean: Tensor
    variance: Tensor
    model: SingleTaskGP


@torch.no_grad()
def sequential_discrepancy_update(
    model: SingleTaskGP,
    inputs: Tensor,
    observations: Tensor,
    physical_model: Callable[[Tensor], Tensor],
    *,
    observation_variance: Tensor | None = None,
) -> OnlineDiscrepancyResult:
    """Predict then condition a residual GP on each ordered observation.

    The input model is trained on residuals, not full physical responses.
    The physical callable returns shape (n,) in original output units.
    Inputs may include time, controls or domain features. The caller orders
    rows causally and supplies a fixed physical baseline throughout.
    NaN responses produce a forecast but no conditioning. Fixed-noise GPs
    require positive observation_variance of shape (n,1) in original units.
    Learned-noise GPs must omit it. Returned variances are latent residual
    variances, excluding measurement noise and physical-model uncertainty.
    Hyperparameters and transforms are not refitted.
    """
    if (
        inputs.ndim != 2
        or not inputs.numel()
        or not inputs.is_floating_point()
        or not torch.isfinite(inputs).all()
        or observations.shape != (len(inputs), 1)
        or observations.dtype != inputs.dtype
        or observations.device != inputs.device
        or torch.isinf(observations).any()
        or model.num_outputs != 1
        or model.batch_shape
    ):
        raise ValueError("Expected aligned unbatched scalar residual GP data.")
    if observation_variance is not None and (
        observation_variance.shape != observations.shape
        or observation_variance.dtype != inputs.dtype
        or observation_variance.device != inputs.device
        or not torch.isfinite(observation_variance).all()
        or (observation_variance <= 0).any()
    ):
        raise ValueError("Expected positive aligned observation variance.")
    baseline = physical_model(inputs)
    if (
        baseline.shape != (len(inputs),)
        or baseline.dtype != inputs.dtype
        or baseline.device != inputs.device
        or not torch.isfinite(baseline).all()
    ):
        raise ValueError("Physical baseline must return finite aligned scalar predictions.")
    current = model
    means, variances = [], []
    for i in range(len(inputs)):
        x = inputs[i : i + 1]
        posterior = current.posterior(x)
        means.append(posterior.mean.reshape(1) + baseline[i])
        variances.append(posterior.variance.reshape(1))
        if not observations[i].isnan().any():
            residual = observations[i : i + 1] - baseline[i]
            kwargs = {}
            if observation_variance is not None:
                kwargs["noise"] = observation_variance[i : i + 1]
            current = current.condition_on_observations(X=x, Y=residual, **kwargs)
    return OnlineDiscrepancyResult(torch.stack(means), torch.stack(variances), current)


@torch.no_grad()
def transition_discrepancy_data(
    times: Tensor,
    states: Tensor,
    transition: Callable[[Tensor, Tensor, Tensor], Tensor],
    *,
    component: int = 0,
) -> tuple[Tensor, Tensor]:
    """Build physical transition residuals from independently measured states.

    Features are [previous state, previous time, duration], and targets are
    next-state minus physical prediction for one component. A missing
    previous state invalidates the interval; missing next components are
    omitted. Filtered states may be substituted only as a plug-in
    approximation; their errors are not independent observation noise.
    """
    if (
        times.ndim != 1
        or times.numel() < 2
        or not times.is_floating_point()
        or not torch.isfinite(times).all()
        or not (times.diff() > 0).all()
        or states.ndim != 2
        or states.shape[0] != len(times)
        or states.dtype != times.dtype
        or states.device != times.device
        or torch.isinf(states).any()
        or not 0 <= component < states.shape[1]
    ):
        raise ValueError("Expected aligned increasing times and state observations.")
    valid = torch.isfinite(states[:-1]).all(dim=-1) & states[1:, component].isfinite()
    features = torch.cat((states[:-1], times[:-1, None], times.diff()[:, None]), dim=-1)
    targets = []
    for i in valid.nonzero().flatten().tolist():
        predicted = transition(states[i], times[i], times[i + 1])
        if predicted.shape != states[i].shape or not torch.isfinite(predicted).all():
            raise ValueError("Transition must return a finite state vector.")
        targets.append(states[i + 1, component] - predicted[component])
    residuals = torch.stack(targets)[:, None] if targets else states.new_empty((0, 1))
    return features[valid], residuals
