"""Multichannel finite-state GP with independently calibrated colored error."""

from dataclasses import replace

import torch
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal
from linear_operator.operators import DenseLinearOperator
from torch import Tensor, nn

from robotorchan.models.temporal.multivariate_state import MultiOutputStateSpaceMaternGP
from robotorchan.temporal.kalman import KalmanResult
from robotorchan.temporal.multivariate_state import (
    coregionalized_state_space,
    multivariate_future_moments,
    multivariate_smoothed_moments,
)
from robotorchan.temporal.observation_noise import (
    CorrelatedObservationState,
    correlated_observation_state,
    filter_correlated_observations,
)
from robotorchan.temporal.state_space import matern_state_space


class MultiOutputColoredNoiseStateSpaceGP(MultiOutputStateSpaceMaternGP):
    """Separate signal and colored error mixtures with independent priors.

    Error amplitudes are in error_mixing; the latent error processes have
    unit variance. Error parameters are fixed by default for calibration.
    Learning both mixtures is potentially weakly identifiable.
    """

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        train_Yvar: Tensor | None = None,
        *,
        error_lengthscales: Tensor,
        error_mixing: Tensor,
        error_nus: tuple[float, ...],
        learn_error: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(train_X, train_Y, train_Yvar, **kwargs)
        r = len(error_nus)
        if not r or any(nu not in (0.5, 1.5, 2.5) for nu in error_nus):
            raise ValueError("error_nus must contain half-integer Matern orders")
        for value, shape in (
            (error_lengthscales, (r,)),
            (error_mixing, (self.num_outputs, r)),
        ):
            if (
                value.shape != shape
                or value.dtype != train_X.dtype
                or value.device != train_X.device
                or not torch.isfinite(value).all()
            ):
                raise ValueError("invalid error parameter shape or dtype/device")
        if (error_lengthscales <= 0).any():
            raise ValueError("error lengthscales must be positive")
        self.error_nus = tuple(error_nus)
        for name, value in (
            ("log_error_lengthscales", error_lengthscales.log()),
            ("error_mixing", error_mixing),
        ):
            value = value.detach().clone()
            if learn_error:
                self.register_parameter(name, nn.Parameter(value))
            else:
                self.register_buffer(name, value)

    @property
    def error_lengthscales(self) -> Tensor:
        return self.log_error_lengthscales.exp()

    def observation_state(self) -> CorrelatedObservationState:
        components = [
            matern_state_space(ell, ell.new_ones(()), nu=nu)
            for ell, nu in zip(self.error_lengthscales, self.error_nus, strict=True)
        ]
        error = coregionalized_state_space(components, self.error_mixing)
        return correlated_observation_state(self.state_space(), error)

    def filter(self) -> KalmanResult:
        return filter_correlated_observations(
            self.observation_state(),
            self.raw_train_X[:, 0],
            self.raw_train_Y - self.mean_constant,
            self.noise_variance,
            noise_covariance=self.noise_covariance,
        )

    def component_posterior(self, X: Tensor) -> GPyTorchPosterior:
        """Joint output order: all signal channels, then all error channels."""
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
        q, m = query.shape[-1], self.num_outputs
        state = self.observation_state()
        H = torch.cat((state.signal_projection, state.noise_projection), dim=0)
        y = self.raw_train_Y - self.mean_constant
        noise = self.noise_variance
        if (query >= times[-1]).all():
            mean, cov = multivariate_future_moments(
                replace(state.system, H=H), self.filter(), times[-1], query
            )
        else:
            moments = [
                multivariate_smoothed_moments(
                    state.system,
                    times,
                    y,
                    noise,
                    row,
                    projection=H,
                    noise_covariance=self.noise_covariance,
                )
                for row in query.reshape(-1, q)
            ]
            means, covs = zip(*moments, strict=True)
            mean = torch.stack(means).reshape(*query.shape, 2 * m)
            cov = torch.stack(covs).reshape(*query.shape[:-1], 2 * q * m, 2 * q * m)
        mean = mean + torch.cat((self.mean_constant, torch.zeros_like(self.mean_constant)))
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
        """Latent signal by default; noisy predictions include both error types."""
        p = self.component_posterior(X)
        q, m = X.shape[-2], self.num_outputs
        ids = list(range(m)) if output_indices is None else output_indices
        if not ids or len(set(ids)) != len(ids) or any(i < 0 or i >= m for i in ids):
            raise ValueError("invalid output indices")
        eye = torch.eye(m, dtype=X.dtype, device=X.device)
        observed = isinstance(observation_noise, Tensor) or observation_noise
        H = torch.cat((eye, eye if observed else torch.zeros_like(eye)), dim=-1)[ids]
        A = torch.kron(torch.eye(q, dtype=X.dtype, device=X.device), H.contiguous())
        mean = p.mean @ H.T
        cov = A @ p.distribution.covariance_matrix @ A.T
        if observed:
            if isinstance(observation_noise, Tensor):
                if (
                    observation_noise.dtype != X.dtype
                    or observation_noise.device != X.device
                    or not torch.isfinite(observation_noise).all()
                    or (observation_noise < 0).any()
                ):
                    raise ValueError("prediction variance must be finite and nonnegative")
                extra = torch.broadcast_to(observation_noise, mean.shape)
            else:
                if self.log_noise is None:
                    raise ValueError("fixed white noise requires explicit prediction variance")
                extra = self.noise_variance[ids].expand_as(mean)
            cov = cov + torch.diag_embed(extra.flatten(-2))
            if self.noise_covariance is not None:
                R = self.noise_covariance[ids][:, ids]
                cov = cov + torch.kron(torch.eye(q, dtype=X.dtype, device=X.device), R.contiguous())
        posterior = GPyTorchPosterior(
            MultitaskMultivariateNormal(mean, DenseLinearOperator(cov), interleaved=True)
        )
        if posterior_transform is not None:
            return posterior_transform(posterior=posterior, X=X)
        return posterior
