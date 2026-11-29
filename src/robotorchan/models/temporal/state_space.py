"""BoTorch model backed by exact Matérn state-space inference."""

import math

import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
from linear_operator.operators import DenseLinearOperator
from torch import Tensor, nn

from robotorchan.models.base import FittableModelMixin, SupervisedTrainingDataMixin
from robotorchan.temporal.axis import validate_times
from robotorchan.temporal.kalman import KalmanResult, kalman_filter
from robotorchan.temporal.state_posterior import future_matern_moments, smoothed_query_moments
from robotorchan.temporal.state_space import matern_state_space


class StateSpaceMaternGP(SupervisedTrainingDataMixin, FittableModelMixin, Model):
    """Unbatched, scalar-output exact GP on a single time coordinate.

    Kalman innovations provide the training likelihood. The native BoTorch
    Gaussian posterior retains the full covariance between query points.
    Future-only queries use the last filtered state; historical queries
    use a merged timeline and RTS cross-covariances. No dense training
    covariance or GPyTorch MLL is built. Parameters use original units.
    """

    supports_input_gradients = True

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        train_Yvar: Tensor | None = None,
        *,
        nu: float = 1.5,
        lengthscale: float | None = None,
        outputscale: float | None = None,
        noise_variance: float | None = None,
        mean: float | None = None,
    ) -> None:
        super().__init__()
        if train_X.ndim != 2 or train_X.shape[-1] != 1:
            raise ValueError("train_X must have shape (n, 1)")
        times = train_X[:, 0]
        validate_times(times)
        if (times[1:] <= times[:-1]).any():
            raise ValueError("training times must be strictly increasing")
        if train_Y.shape != train_X.shape or torch.isinf(train_Y).any():
            raise ValueError("train_Y must match train_X and may contain NaN only")
        if train_Y.dtype != train_X.dtype or train_Y.device != train_X.device:
            raise ValueError("training tensors must share dtype and device")
        finite = train_Y[torch.isfinite(train_Y)]
        if not finite.numel():
            raise ValueError("at least one finite observation is required")
        if train_Yvar is not None:
            if (
                train_Yvar.shape != train_Y.shape
                or train_Yvar.dtype != train_Y.dtype
                or train_Yvar.device != train_Y.device
                or not torch.isfinite(train_Yvar).all()
                or (train_Yvar <= 0).any()
            ):
                raise ValueError("train_Yvar must match train_Y and contain positive variances")
            if noise_variance is not None:
                raise ValueError("choose fixed train_Yvar or learned noise_variance, not both")
        if nu not in (0.5, 1.5, 2.5):
            raise ValueError("nu must be 0.5, 1.5 or 2.5")
        self.nu = nu
        self._store_supervised_training_data(train_X, train_Y, train_Yvar)
        span = (times[-1] - times[0]).item()
        initial_var = max(finite.var(unbiased=False).item(), 1e-6)
        ell = max(span / 4, 1e-6) if lengthscale is None else lengthscale
        var = initial_var if outputscale is None else outputscale
        noise = max(0.05 * initial_var, 1e-8) if noise_variance is None else noise_variance
        for value in (ell, var, noise):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("covariance parameters must be positive and finite")
        center = finite.mean().item() if mean is None else mean
        if not math.isfinite(center):
            raise ValueError("mean must be finite")
        self.log_lengthscale = nn.Parameter(times.new_tensor(math.log(ell)))
        self.log_outputscale = nn.Parameter(times.new_tensor(math.log(var)))
        self.mean_constant = nn.Parameter(times.new_tensor(center))
        if train_Yvar is None:
            self.log_noise = nn.Parameter(times.new_tensor(math.log(noise)))
        else:
            self.register_parameter("log_noise", None)

    @property
    def num_outputs(self) -> int:
        return 1

    @property
    def batch_shape(self) -> torch.Size:
        return torch.Size()

    @property
    def lengthscale(self) -> Tensor:
        return self.log_lengthscale.exp()

    @property
    def outputscale(self) -> Tensor:
        return self.log_outputscale.exp()

    @property
    def noise_variance(self) -> Tensor:
        if self.log_noise is not None:
            return self.log_noise.exp()
        return self.raw_train_Yvar.squeeze(-1)

    def state_space(self):
        """Construct current centered stationary state-space representation."""
        return matern_state_space(self.lengthscale, self.outputscale, nu=self.nu)

    def filter(self) -> KalmanResult:
        """Filter the current training sequence in original outcome units."""
        return kalman_filter(
            self.state_space(),
            self.raw_train_X[:, 0],
            self.raw_train_Y[:, 0] - self.mean_constant,
            self.noise_variance,
        )

    def prepare_future_prediction(self) -> None:
        """Freeze a terminal-state snapshot for repeated inference.

        Call after fitting, with model parameters frozen. The snapshot is
        nonpersistent and is discarded when entering training mode.
        """
        if self.training or any(p.requires_grad for p in self.parameters()):
            raise RuntimeError("Future prediction preparation requires eval and frozen parameters")
        with torch.no_grad():
            self._future_filter = kalman_filter(
                self.state_space(),
                self.raw_train_X[:, 0],
                self.raw_train_Y[:, 0] - self.mean_constant,
                self.noise_variance,
                retain_history=False,
            )
            self._future_nu = self.nu
            self._future_snapshot = tuple(
                t.detach().clone() for t in (*self.parameters(), *self.buffers())
            )

    def clear_future_prediction(self) -> None:
        """Discard the optional inference snapshot."""
        self._future_filter = None
        self._future_snapshot = None

    def train(self, mode: bool = True):
        if mode:
            self.clear_future_prediction()
        return super().train(mode)

    def _terminal_filter(self, system, times, centered, noise) -> KalmanResult:
        cached = getattr(self, "_future_filter", None)
        if cached is not None:
            current = (*self.parameters(), *self.buffers())
            snapshot = self._future_snapshot
            if (
                not self.training
                and not any(p.requires_grad for p in self.parameters())
                and self.nu == self._future_nu
                and len(current) == len(snapshot)
                and all(
                    a.device == b.device
                    and a.dtype == b.dtype
                    and a.shape == b.shape
                    and torch.allclose(a, b, rtol=0, atol=0, equal_nan=True)
                    for a, b in zip(current, snapshot, strict=True)
                )
            ):
                return cached
            self.clear_future_prediction()
        return kalman_filter(system, times, centered, noise, retain_history=False)

    def append_observations(self, X: Tensor, Y: Tensor, Yvar: Tensor | None = None) -> None:
        """Update fixed-parameter filtering in place; retain history for smoothing.

        Requires eval mode and frozen parameters. The new observations must
        arrive strictly after the previous time. No hyperparameters are fitted.
        """
        if self.training or any(p.requires_grad for p in self.parameters()):
            raise RuntimeError("Observation updates require eval and frozen parameters")
        old_x, old_y, old_var = self.raw_train_X, self.raw_train_Y, self.raw_train_Yvar
        if X.ndim != 2 or X.shape[-1] != 1 or Y.shape != X.shape:
            raise ValueError("X and Y must have shape (n, 1)")
        if any(v.dtype != old_x.dtype or v.device != old_x.device for v in (X, Y)):
            raise ValueError("New observations must match training dtype and device")
        if (old_var is None) != (Yvar is None):
            raise ValueError("New noise specification must match the existing model")
        if Yvar is not None and Yvar.shape != Y.shape:
            raise ValueError("Yvar must match Y")
        with torch.no_grad():
            system = self.state_space()
            previous = self._terminal_filter(
                system, old_x[:, 0], old_y[:, 0] - self.mean_constant, self.noise_variance
            )
            new = kalman_filter(
                system,
                X[:, 0],
                Y[:, 0] - self.mean_constant,
                self.noise_variance if Yvar is None else Yvar[:, 0],
                retain_history=False,
                initial_state=(
                    old_x[-1, 0],
                    previous.filtered_mean[-1],
                    previous.filtered_covariance[-1],
                ),
            )
            combined_var = None if Yvar is None else torch.cat((old_var, Yvar))
            self._store_supervised_training_data(
                torch.cat((old_x, X)), torch.cat((old_y, Y)), combined_var
            )
            self._future_filter = KalmanResult(
                new.predicted_mean,
                new.predicted_covariance,
                new.filtered_mean,
                new.filtered_covariance,
                new.transitions,
                previous.log_likelihood + new.log_likelihood,
            )
            self._future_nu = self.nu
            self._future_snapshot = tuple(
                t.detach().clone() for t in (*self.parameters(), *self.buffers())
            )

    def log_likelihood(self) -> Tensor:
        """Exact Gaussian innovations log likelihood at current parameters."""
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
        """Joint posterior at arbitrary times, preserving BoTorch t-batch shape."""
        if output_indices not in (None, [0]):
            raise ValueError("only output index 0 is supported")
        times = self.raw_train_X[:, 0]
        if (
            X.ndim < 2
            or X.shape[-1] != 1
            or not X.shape[-2]
            or X.dtype != times.dtype
            or X.device != times.device
            or not torch.isfinite(X).all()
        ):
            raise ValueError("X must be finite (..., q, 1) with the training dtype/device")
        query = X.squeeze(-1)
        system = self.state_space()
        centered = self.raw_train_Y[:, 0] - self.mean_constant
        noise = self.noise_variance
        if (query >= times[-1]).all():
            filtered = self._terminal_filter(system, times, centered, noise)
            mean, covariance = future_matern_moments(
                system,
                filtered,
                times[-1],
                query,
                lengthscale=self.lengthscale,
                variance=self.outputscale,
                nu=self.nu,
            )
        else:
            q = query.shape[-1]
            moments = [
                smoothed_query_moments(system, times, centered, noise, row)
                for row in query.reshape(-1, q)
            ]
            means, covariances = zip(*moments, strict=True)
            mean = torch.stack(means).reshape(query.shape)
            covariance = torch.stack(covariances).reshape(*query.shape, q)
        if isinstance(observation_noise, Tensor):
            if (
                observation_noise.dtype != X.dtype
                or observation_noise.device != X.device
                or not torch.isfinite(observation_noise).all()
                or (observation_noise < 0).any()
            ):
                raise ValueError("prediction noise must be finite, nonnegative and match X")
            prediction_noise = torch.broadcast_to(observation_noise, X.shape).squeeze(-1)
            covariance = covariance + torch.diag_embed(prediction_noise)
        elif observation_noise:
            if self.log_noise is None:
                raise ValueError("fixed-noise models require explicit prediction noise")
            covariance = covariance + torch.diag_embed(self.noise_variance.expand_as(mean))
        distribution = MultivariateNormal(
            mean + self.mean_constant, DenseLinearOperator(covariance)
        )
        posterior = GPyTorchPosterior(distribution)
        if posterior_transform is not None:
            return posterior_transform(posterior=posterior, X=X)
        return posterior
