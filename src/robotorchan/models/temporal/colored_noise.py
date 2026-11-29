"""Exact scalar Matérn signal with independent colored measurement error."""

import math
from dataclasses import replace

import torch
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal, MultitaskMultivariateNormal
from linear_operator.operators import DenseLinearOperator
from torch import Tensor, nn

from robotorchan.models.temporal.state_space import StateSpaceMaternGP
from robotorchan.temporal.kalman import KalmanResult
from robotorchan.temporal.multivariate_state import (
    multivariate_future_moments,
    multivariate_smoothed_moments,
)
from robotorchan.temporal.observation_noise import (
    CorrelatedObservationState,
    correlated_observation_state,
    filter_correlated_observations,
)
from robotorchan.temporal.state_space import matern_state_space


class ColoredNoiseStateSpaceGP(StateSpaceMaternGP):
    """Learn a scalar latent signal and a separate correlated measurement error.

    By default the error process is fixed to supplied calibration values.
    Learning both processes can be weakly identifiable. Original units are
    retained; white noise is independent at each observation.
    """

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        train_Yvar: Tensor | None = None,
        *,
        error_lengthscale: float,
        error_variance: float,
        error_nu: float = 0.5,
        learn_error: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(train_X, train_Y, train_Yvar, **kwargs)
        if error_nu not in (0.5, 1.5, 2.5):
            raise ValueError("error_nu must be 0.5, 1.5 or 2.5")
        self.error_nu = error_nu
        for name, value in (
            ("log_error_lengthscale", error_lengthscale),
            ("log_error_variance", error_variance),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("colored error parameters must be positive and finite")
            tensor = train_X.new_tensor(math.log(value))
            if learn_error:
                self.register_parameter(name, nn.Parameter(tensor))
            else:
                self.register_buffer(name, tensor)

    @property
    def error_lengthscale(self) -> Tensor:
        return self.log_error_lengthscale.exp()

    @property
    def error_variance(self) -> Tensor:
        return self.log_error_variance.exp()

    def observation_state(self) -> CorrelatedObservationState:
        """Construct independent signal and measurement-error states."""
        signal = self.state_space()
        error = matern_state_space(self.error_lengthscale, self.error_variance, nu=self.error_nu)
        return correlated_observation_state(signal, error)

    def filter(self) -> KalmanResult:
        """Condition on observed signal plus error, not signal alone."""
        return filter_correlated_observations(
            self.observation_state(),
            self.raw_train_X[:, 0],
            self.raw_train_Y - self.mean_constant,
            self.noise_variance.reshape(-1, 1) if self.log_noise is None else self.noise_variance,
        )

    def component_posterior(self, X: Tensor) -> GPyTorchPosterior:
        """Joint signal/error posterior with shape (..., q, 2)."""
        times = self.raw_train_X[:, 0]
        if (
            X.ndim < 2
            or X.shape[-1] != 1
            or not X.shape[-2]
            or X.dtype != times.dtype
            or X.device != times.device
            or not torch.isfinite(X).all()
        ):
            raise ValueError("X must be finite (..., q, 1) with training dtype/device")
        query = X.squeeze(-1)
        q = query.shape[-1]
        state = self.observation_state()
        H = torch.cat((state.signal_projection, state.noise_projection), dim=0)
        y = self.raw_train_Y - self.mean_constant
        noise = self.noise_variance
        if noise.ndim == 1:
            noise = noise[:, None]
        if (query >= times[-1]).all():
            result = filter_correlated_observations(state, times, y, noise)
            mean, cov = multivariate_future_moments(
                replace(state.system, H=H), result, times[-1], query
            )
        else:
            moments = [
                multivariate_smoothed_moments(state.system, times, y, noise, row, projection=H)
                for row in query.reshape(-1, q)
            ]
            means, covs = zip(*moments, strict=True)
            mean = torch.stack(means).reshape(*query.shape, 2)
            cov = torch.stack(covs).reshape(*query.shape[:-1], 2 * q, 2 * q)
        mean = mean + torch.stack((self.mean_constant, self.mean_constant.new_zeros(())))
        return GPyTorchPosterior(
            MultitaskMultivariateNormal(mean, DenseLinearOperator(cov), interleaved=True)
        )

    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform=None,
        **kwargs,
    ) -> GPyTorchPosterior:
        """Return signal by default, or signal plus colored and white noise.

        A tensor observation_noise specifies white measurement variance
        and requests the observation posterior.
        """
        if output_indices not in (None, [0]):
            raise ValueError("only output index 0 is supported")
        components = self.component_posterior(X)
        q = X.shape[-2]
        cov = components.distribution.covariance_matrix
        if isinstance(observation_noise, Tensor) or observation_noise:
            mean = components.mean.sum(-1)
            cov = cov.reshape(*X.shape[:-2], q, 2, q, 2).sum(dim=(-3, -1))
            if isinstance(observation_noise, Tensor):
                if (
                    observation_noise.dtype != X.dtype
                    or observation_noise.device != X.device
                    or not torch.isfinite(observation_noise).all()
                    or (observation_noise < 0).any()
                ):
                    raise ValueError("prediction variance must be finite and nonnegative")
                extra = torch.broadcast_to(observation_noise, X.shape).squeeze(-1)
            else:
                if self.log_noise is None:
                    raise ValueError("fixed white noise requires explicit prediction variance")
                extra = self.noise_variance.expand_as(mean)
            cov = cov + torch.diag_embed(extra)
        else:
            mean = components.mean[..., 0]
            cov = cov[..., ::2, ::2]
        posterior = GPyTorchPosterior(MultivariateNormal(mean, DenseLinearOperator(cov)))
        if posterior_transform is not None:
            return posterior_transform(posterior=posterior, X=X)
        return posterior
