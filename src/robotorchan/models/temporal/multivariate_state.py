"""Exact finite-state multi-output Matérn GP with learned coregionalization."""

import math

import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal
from linear_operator.operators import DenseLinearOperator
from torch import Tensor, nn

from robotorchan.models.base import FittableModelMixin, SupervisedTrainingDataMixin
from robotorchan.temporal.axis import validate_times
from robotorchan.temporal.kalman import KalmanResult
from robotorchan.temporal.multivariate_state import (
    coregionalized_state_space,
    multivariate_future_moments,
    multivariate_kalman_filter,
    multivariate_smoothed_moments,
)
from robotorchan.temporal.state_space import matern_state_space


class MultiOutputStateSpaceMaternGP(SupervisedTrainingDataMixin, FittableModelMixin, Model):
    """Finite mixture of independent unit-variance Matérn latent processes.

    Mixing weights carry component amplitudes, avoiding a redundant
    latent variance parameter. Each output has a constant mean and either
    learned diagonal noise or fixed observation variances. Training inputs
    are (n, 1), outcomes (n, m) with NaN missing entries. A supplied mixing
    matrix can be fixed for known spatial covariance factors. With identical
    Matern orders, shared_lengthscale ties all latent temporal parameters,
    preserving separability throughout learning. Optional noise_factor
    adds a contemporaneous covariance LL^T to the diagonal white noise.
    The factor may be calibrated or learned; its rotation is not identifiable.
    """

    supports_input_gradients = True

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        train_Yvar: Tensor | None = None,
        *,
        nus: tuple[float, ...] = (1.5, 0.5),
        lengthscales: Tensor | None = None,
        mixing: Tensor | None = None,
        learn_mixing: bool = True,
        shared_lengthscale: bool = False,
        noise_factor: Tensor | None = None,
        learn_noise_factor: bool = False,
    ) -> None:
        super().__init__()
        if train_X.ndim != 2 or train_X.shape[-1] != 1:
            raise ValueError("train_X must have shape (n, 1)")
        times = train_X[:, 0]
        validate_times(times)
        if (times.diff() <= 0).any():
            raise ValueError("training times must strictly increase")
        if (
            train_Y.ndim != 2
            or len(train_Y) != len(times)
            or not train_Y.shape[1]
            or train_Y.dtype != times.dtype
            or train_Y.device != times.device
            or torch.isinf(train_Y).any()
            or not torch.isfinite(train_Y).any(dim=0).all()
        ):
            raise ValueError("each outcome column needs observed values and matching dtype/device")
        if not nus or any(nu not in (0.5, 1.5, 2.5) for nu in nus):
            raise ValueError("nus must contain supported half-integer Matern orders")
        if shared_lengthscale and len(set(nus)) != 1:
            raise ValueError("shared_lengthscale requires identical Matern orders")
        self.shared_lengthscale = shared_lengthscale
        self.nus = tuple(nus)
        r, m = len(nus), train_Y.shape[1]
        self._store_supervised_training_data(train_X, train_Y, train_Yvar)
        center = torch.nanmean(train_Y, dim=0)
        scale = torch.nanmean((train_Y - center).square(), dim=0).clamp_min(1e-6).sqrt()
        if lengthscales is None:
            span = (times[-1] - times[0]).clamp_min(1e-6)
            if shared_lengthscale:
                lengthscales = (span / 4).reshape(1)
            else:
                lengthscales = span / torch.arange(2, 2 + r, dtype=times.dtype, device=times.device)
        if mixing is None:
            phase = torch.arange(m * r, dtype=times.dtype, device=times.device).reshape(m, r)
            mixing = scale[:, None] * (0.7 + 0.3 * phase.cos()) / math.sqrt(r)
        length_shape = (1,) if shared_lengthscale else (r,)
        for value, shape in ((lengthscales, length_shape), (mixing, (m, r))):
            if (
                value.shape != shape
                or value.dtype != times.dtype
                or value.device != times.device
                or not torch.isfinite(value).all()
            ):
                raise ValueError("initial parameters must have expected shape and dtype/device")
        if (lengthscales <= 0).any():
            raise ValueError("lengthscales must be positive")
        self.log_lengthscales = nn.Parameter(lengthscales.detach().clone().log())
        if learn_mixing:
            self.mixing = nn.Parameter(mixing.detach().clone())
        else:
            self.register_buffer("mixing", mixing.detach().clone())
        self.mean_constant = nn.Parameter(center.detach().clone())
        if train_Yvar is None:
            self.log_noise = nn.Parameter((0.05 * scale.square()).clamp_min(1e-8).log())
        else:
            if (
                train_Yvar.shape != train_Y.shape
                or train_Yvar.dtype != times.dtype
                or train_Yvar.device != times.device
                or not torch.isfinite(train_Yvar).all()
                or (train_Yvar <= 0).any()
            ):
                raise ValueError("fixed observation variances must be positive and match train_Y")
            self.register_parameter("log_noise", None)

        if learn_noise_factor and noise_factor is None:
            raise ValueError("learning a noise factor requires an initial factor")
        if noise_factor is not None:
            if (
                noise_factor.ndim != 2
                or noise_factor.shape[0] != m
                or not noise_factor.shape[1]
                or noise_factor.dtype != times.dtype
                or noise_factor.device != times.device
                or not torch.isfinite(noise_factor).all()
            ):
                raise ValueError("noise_factor must be finite (m,r) with training dtype/device")
            if learn_noise_factor:
                self.noise_factor = nn.Parameter(noise_factor.detach().clone())
            else:
                self.register_buffer("noise_factor", noise_factor.detach().clone())
        else:
            self.register_buffer("noise_factor", None)

    @property
    def noise_covariance(self) -> Tensor | None:
        """Additional same-time channel covariance, excluding diagonal noise."""
        if self.noise_factor is None:
            return None
        return self.noise_factor @ self.noise_factor.T

    @property
    def num_outputs(self) -> int:
        return self.raw_train_Y.shape[-1]

    @property
    def batch_shape(self) -> torch.Size:
        return torch.Size()

    @property
    def lengthscales(self) -> Tensor:
        values = self.log_lengthscales.exp()
        return values.expand(len(self.nus)) if self.shared_lengthscale else values

    @property
    def noise_variance(self) -> Tensor:
        if self.log_noise is not None:
            return self.log_noise.exp()
        return self.raw_train_Yvar

    def state_space(self):
        """Build the current finite-state latent mixture."""
        components = [
            matern_state_space(ell, ell.new_ones(()), nu=nu)
            for ell, nu in zip(self.lengthscales, self.nus, strict=True)
        ]
        return coregionalized_state_space(components, self.mixing)

    def filter(self) -> KalmanResult:
        """Filter the centered multichannel training sequence."""
        return multivariate_kalman_filter(
            self.state_space(),
            self.raw_train_X[:, 0],
            self.raw_train_Y - self.mean_constant,
            self.noise_variance,
            noise_covariance=self.noise_covariance,
        )

    def log_likelihood(self) -> Tensor:
        """Exact innovations likelihood of observed channels."""
        return self.filter().log_likelihood

    def fit(self, *, steps: int = 100, lr: float = 0.05) -> None:
        """Optimize the innovations likelihood with Adam and retain best iterate.

        Does not construct a GPyTorch MLL. The constant mean and positive
        covariance parameters are jointly learned unless noise is fixed.
        """
        if type(steps) is not int or steps < 1 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("steps and lr must be positive")
        self.train()
        parameters = list(self.parameters())
        optimizer = torch.optim.Adam(parameters, lr=lr)
        best_loss = float("inf")
        best = [p.detach().clone() for p in parameters]
        try:
            for step in range(steps + 1):
                optimizer.zero_grad(set_to_none=True)
                loss = -self.log_likelihood()
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite state-space likelihood; check scaling")
                if loss.item() < best_loss:
                    best_loss = loss.item()
                    best = [p.detach().clone() for p in parameters]
                if step == steps:
                    break
                loss.backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
                    raise RuntimeError("nonfinite state-space gradient; check scaling")
                optimizer.step()
        finally:
            with torch.no_grad():
                for p, value in zip(parameters, best, strict=True):
                    p.copy_(value)
            self.eval()

    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform=None,
        **kwargs,
    ) -> GPyTorchPosterior:
        """Return joint time/output Gaussian moments, including historical queries."""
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
        system = self.state_space()
        y = self.raw_train_Y - self.mean_constant
        noise = self.noise_variance
        if (query >= times[-1]).all():
            result = self.filter()
            mean, cov = multivariate_future_moments(system, result, times[-1], query)
        else:
            moments = [
                multivariate_smoothed_moments(
                    system, times, y, noise, row, noise_covariance=self.noise_covariance
                )
                for row in query.reshape(-1, q)
            ]
            means, covs = zip(*moments, strict=True)
            mean = torch.stack(means).reshape(*query.shape, m)
            cov = torch.stack(covs).reshape(*query.shape[:-1], q * m, q * m)
        mean = mean + self.mean_constant
        ids = list(range(m)) if output_indices is None else output_indices
        if not ids or len(set(ids)) != len(ids) or any(i < 0 or i >= m for i in ids):
            raise ValueError("invalid output indices")
        indices = torch.arange(q, device=X.device)[:, None] * m + X.new_tensor(ids).long()
        indices = indices.flatten()
        mean = mean[..., ids]
        cov = cov[..., indices, :][..., :, indices]
        if isinstance(observation_noise, Tensor):
            if (
                observation_noise.dtype != X.dtype
                or observation_noise.device != X.device
                or not torch.isfinite(observation_noise).all()
                or (observation_noise < 0).any()
            ):
                raise ValueError("prediction noise must be finite, nonnegative and match X")
            extra = torch.broadcast_to(observation_noise, mean.shape)
            cov = cov + torch.diag_embed(extra.flatten(-2))
        elif observation_noise:
            if self.log_noise is None:
                raise ValueError("fixed noise requires explicit prediction variance")
            extra = noise[ids].expand_as(mean)
            cov = cov + torch.diag_embed(extra.flatten(-2))
        if (isinstance(observation_noise, Tensor) or observation_noise) and (
            self.noise_covariance is not None
        ):
            R = self.noise_covariance[ids][:, ids]
            eye = torch.eye(q, dtype=X.dtype, device=X.device)
            cov = cov + torch.kron(eye, R.contiguous())
        distribution = MultitaskMultivariateNormal(mean, DenseLinearOperator(cov), interleaved=True)
        posterior = GPyTorchPosterior(distribution)
        if posterior_transform is not None:
            return posterior_transform(posterior=posterior, X=X)
        return posterior
