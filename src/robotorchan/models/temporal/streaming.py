"""Replay-free Gaussian streaming updates with fixed inducing locations and kernel."""

import math
from copy import deepcopy

import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import GaussianLikelihood
from linear_operator.operators import DenseLinearOperator
from torch import Tensor

from robotorchan.models.standard.variational import SingleTaskVariationalGP
from robotorchan.temporal.online import temporal_forgetting_weights


class StreamingVariationalGP(Model):
    """Fixed-kernel Gaussian variational streaming posterior.

    Initialize from a fitted scalar SVGP using its inducing posterior in
    original function units. Future updates use only new observations and
    the inducing posterior. Conditional residual uncertainty is retained in
    predictions. This is a fixed-basis variational update, not exact GP
    conditioning or joint optimization of inducing locations and kernel.
    """

    def __init__(self, model: SingleTaskVariationalGP) -> None:
        super().__init__()
        if (
            model.training
            or model.num_outputs != 1
            or not isinstance(model.likelihood, GaussianLikelihood)
            or getattr(model, "input_transform", None) is not None
            or getattr(model, "outcome_transform", None) is not None
        ):
            raise ValueError("Expected an evaluated scalar untransformed Gaussian SVGP")
        z = model.model.variational_strategy.inducing_points.detach().clone()
        if z.ndim != 2:
            raise ValueError("Expected unbatched inducing locations")
        self.kernel = deepcopy(model.model.covar_module)
        self.mean_module = deepcopy(model.model.mean_module)
        self.requires_grad_(False)
        self.register_buffer("inducing_points", z)
        with torch.no_grad():
            prior = self.kernel(z).to_dense()
            # Small numerical regularization of the inducing covariance.
            jitter = 1e-6 if z.dtype == torch.double else 1e-4
            chol = torch.linalg.cholesky(
                prior + jitter * torch.eye(len(z), device=z.device, dtype=z.dtype)
            )
            posterior = model.posterior(z)
            m = posterior.mean[:, 0] - self.mean_module(z)
            s = posterior.mvn.covariance_matrix
            whitened_mean = torch.linalg.solve_triangular(chol, m[:, None], upper=False)
            left = torch.linalg.solve_triangular(chol, s, upper=False)
            whitened_cov = torch.linalg.solve_triangular(chol, left.T, upper=False).T
            whitened_cov = (whitened_cov + whitened_cov.T) * 0.5
            precision = torch.cholesky_inverse(torch.linalg.cholesky(whitened_cov))
            self.register_buffer("prior_chol", chol)
            self.register_buffer("precision", precision)
            self.register_buffer("natural_mean", precision @ whitened_mean)
            self.register_buffer(
                "noise_variance", model.likelihood.noise.detach().reshape(()).clone()
            )
        self.eval()

    @property
    def num_outputs(self) -> int:
        return 1

    @property
    def batch_shape(self) -> torch.Size:
        return torch.Size()

    def _features(self, X: Tensor) -> Tensor:
        cross = self.kernel(self.inducing_points, X).to_dense()
        return torch.linalg.solve_triangular(self.prior_chol, cross, upper=False)

    @torch.no_grad()
    def append_observations(
        self,
        X: Tensor,
        Y: Tensor,
        *,
        forgetting: float = 1.0,
        Yvar: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> None:
        """Assimilate a new batch once, discounting old likelihood information.

        forgetting=1 preserves all compressed information. A smaller factor
        discounts the previous posterior-to-prior log density ratio.
        Optional weights discount each new Gaussian likelihood separately.
        """
        if (
            X.ndim != 2
            or not len(X)
            or X.shape[-1] != self.inducing_points.shape[-1]
            or Y.shape != (len(X), 1)
        ):
            raise ValueError("Expected aligned nonempty scalar observation matrices")
        if (
            any(
                t.dtype != self.inducing_points.dtype or t.device != self.inducing_points.device
                for t in (X, Y)
            )
            or not torch.isfinite(X).all()
            or not torch.isfinite(Y).all()
        ):
            raise ValueError("Observations must be finite and match model dtype/device")
        if not math.isfinite(forgetting) or not 0 <= forgetting <= 1:
            raise ValueError("forgetting must be in [0, 1]")
        if Yvar is None:
            noise = self.noise_variance.expand(len(X))
        else:
            if (
                Yvar.shape != Y.shape
                or Yvar.dtype != Y.dtype
                or Yvar.device != Y.device
                or not torch.isfinite(Yvar).all()
                or (Yvar <= 0).any()
            ):
                raise ValueError("Yvar must be aligned positive finite variances")
            noise = Yvar[:, 0]
        if weights is None:
            information_weight = noise.reciprocal()
        else:
            if (
                weights.shape != (len(X),)
                or weights.dtype != X.dtype
                or weights.device != X.device
                or not torch.isfinite(weights).all()
                or (weights < 0).any()
                or (weights > 1).any()
            ):
                raise ValueError("weights must be aligned finite values in [0, 1]")
            information_weight = weights / noise
        a = self._features(X)
        eye = torch.eye(len(self.inducing_points), dtype=X.dtype, device=X.device)
        precision = eye + forgetting * (self.precision - eye) + (a * information_weight) @ a.T
        natural_mean = (
            forgetting * self.natural_mean
            + a @ ((Y[:, 0] - self.mean_module(X)) * information_weight)[:, None]
        )
        precision = (precision + precision.T) * 0.5
        if not torch.isfinite(precision).all() or not torch.isfinite(natural_mean).all():
            raise RuntimeError("Nonfinite streaming natural parameters")
        torch.linalg.cholesky(precision)
        self.precision.copy_(precision)
        self.natural_mean.copy_(natural_mean)

    def append_elapsed_observations(
        self,
        X: Tensor,
        Y: Tensor,
        *,
        previous_as_of: float,
        as_of: float,
        half_life: float,
        time_dim: int = 0,
        Yvar: Tensor | None = None,
    ) -> None:
        """Apply elapsed-time discounting to compressed and new information.

        The caller must supply the reference time of the current compressed
        posterior. Initial SVGP information is treated as anchored at that
        reference time, not retrospectively reweighted. Every new row must
        lie in (previous_as_of, as_of], and must be assimilated only once.
        """
        if X.ndim != 2 or not 0 <= time_dim < X.shape[-1]:
            raise ValueError("Expected matrix inputs and a valid time dimension")
        if (
            not math.isfinite(previous_as_of)
            or not math.isfinite(as_of)
            or as_of <= previous_as_of
        ):
            raise ValueError("Reference times must be finite and strictly increasing")
        times = X[:, time_dim]
        weights = temporal_forgetting_weights(times, as_of=as_of, half_life=half_life)
        if (times <= previous_as_of).any() or (times > as_of).any():
            raise ValueError("New times must lie in (previous_as_of, as_of]")
        forgetting = math.exp2(-(as_of - previous_as_of) / half_life)
        self.append_observations(X, Y, forgetting=forgetting, Yvar=Yvar, weights=weights)

    def posterior(
        self,
        X: Tensor,
        output_indices=None,
        observation_noise=False,
        posterior_transform=None,
        **kwargs,
    ) -> GPyTorchPosterior:
        if output_indices not in (None, [0]):
            raise ValueError("Only output index zero is supported")
        if (
            X.ndim < 2
            or not X.shape[-2]
            or X.shape[-1] != self.inducing_points.shape[-1]
            or X.dtype != self.inducing_points.dtype
            or X.device != self.inducing_points.device
            or not torch.isfinite(X).all()
        ):
            raise ValueError("Expected finite (..., q, d) inputs matching the model")
        a = self._features(X)
        chol = torch.linalg.cholesky(self.precision)
        white_mean = torch.cholesky_solve(self.natural_mean, chol)
        mean = self.mean_module(X) + (a.transpose(-1, -2) @ white_mean).squeeze(-1)
        cov = self.kernel(X).to_dense() - a.transpose(-1, -2) @ a
        cov = cov + a.transpose(-1, -2) @ torch.cholesky_solve(a, chol)
        if isinstance(observation_noise, Tensor):
            if (
                observation_noise.dtype != X.dtype
                or observation_noise.device != X.device
                or not torch.isfinite(observation_noise).all()
                or (observation_noise < 0).any()
            ):
                raise ValueError("Prediction noise must be finite and nonnegative")
            noise = torch.broadcast_to(observation_noise, (*X.shape[:-1], 1)).squeeze(-1)
            cov = cov + torch.diag_embed(noise)
        elif observation_noise:
            cov = cov + torch.diag_embed(self.noise_variance.expand_as(mean))
        cov = (cov + cov.transpose(-1, -2)) * 0.5
        posterior = GPyTorchPosterior(MultivariateNormal(mean, DenseLinearOperator(cov)))
        if posterior_transform is not None:
            return posterior_transform(posterior=posterior, X=X)
        return posterior
