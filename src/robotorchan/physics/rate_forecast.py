"""Predict states by integrating a fitted Gaussian rate model."""

import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal, MultivariateNormal
from linear_operator.operators import DenseLinearOperator
from torch import Tensor

from robotorchan.temporal.forecast import ForecastResult
from robotorchan.temporal.forecasting.recursive import _point_covariance, recursive_forecast


def physical_rate_forecast(
    model: Model,
    initial_state: Tensor,
    times: Tensor,
    *,
    controls: Tensor | None = None,
    num_samples: int = 0,
    covariance_layout: str = "point_major",
) -> ForecastResult:
    """Explicit Euler integration of a GP predicting the complete state rate.

    Model inputs are [state, time, controls] and outputs are state rates,
    optionally with a physical rate mean. Controls are known at each left
    endpoint. The returned trajectory includes the initial state. Pathwise
    sampling reuses the existing coherent recursive Gaussian forecast,
    with a deterministic affine transformation of the rate posterior.
    No observation noise is interpreted as process noise. With zero draws,
    the reported variance is local one-step conditional variance, not
    propagated uncertainty. Refine the supplied time grid for accuracy.
    """
    if (
        initial_state.ndim != 1
        or not initial_state.numel()
        or not initial_state.is_floating_point()
        or not torch.isfinite(initial_state).all()
        or times.ndim != 1
        or len(times) < 2
        or times.dtype != initial_state.dtype
        or times.device != initial_state.device
        or not torch.isfinite(times).all()
        or not (times.diff() > 0).all()
        or model.num_outputs != initial_state.numel()
    ):
        raise ValueError("Expected aligned state, increasing times and rate outputs.")
    if controls is not None and (
        controls.ndim != 2
        or len(controls) != len(times) - 1
        or controls.dtype != times.dtype
        or controls.device != times.device
        or not torch.isfinite(controls).all()
    ):
        raise ValueError("Controls must align with integration intervals.")
    d = initial_state.numel()

    class EulerTransition(Model):
        @property
        def num_outputs(self) -> int:
            return d

        @property
        def batch_shape(self) -> torch.Size:
            return model.batch_shape

        def posterior(self, X, observation_noise=False, **kwargs):
            duration = X[..., d + 1]
            rate_x = torch.cat((X[..., : d + 1], X[..., d + 2 :]), dim=-1)
            rate = model.posterior(rate_x, observation_noise=False)
            q = X.shape[-2]
            mean = X[..., :d] + duration.unsqueeze(-1) * rate.mean
            cov = _point_covariance(rate, q, d, covariance_layout)
            scale = duration.repeat_interleave(d, dim=-1)
            cov = cov * scale.unsqueeze(-1) * scale.unsqueeze(-2)
            # A latent trajectory covariance can be positive semidefinite rather
            # than strictly positive definite. Keep it as a linear operator so
            # the recursive sampler handles its conditional blocks and jitter.
            operator = DenseLinearOperator((cov + cov.transpose(-1, -2)) * 0.5)
            if d == 1:
                distribution = MultivariateNormal(mean.squeeze(-1), operator)
            else:
                distribution = MultitaskMultivariateNormal(mean, operator, interleaved=True)
            return GPyTorchPosterior(distribution)

    features = torch.stack((times[:-1], times.diff()), dim=-1)
    if controls is not None:
        features = torch.cat((features, controls), dim=-1)
    result = recursive_forecast(
        EulerTransition(),
        initial_state.unsqueeze(0),
        steps=len(times) - 1,
        response_lags=[0],
        future_features=features,
        num_samples=num_samples,
        observation_noise=False,
    )
    samples = result.samples
    if samples is not None:
        samples = torch.cat((initial_state.expand(len(samples), 1, d), samples), dim=-2)
    return ForecastResult(
        torch.cat((initial_state.unsqueeze(0), result.mean)),
        torch.cat((initial_state.new_zeros(1, d), result.variance)),
        samples,
    )
