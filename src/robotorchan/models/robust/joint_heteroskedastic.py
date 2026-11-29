"""Joint variational heteroskedastic Gaussian-process surrogate."""

from __future__ import annotations

import math

import torch
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.kernels import Kernel
from gpytorch.means import ConstantMean
from gpytorch.utils.memoize import clear_cache_hook
from torch import Tensor, nn

from robotorchan.models.base import ContinuousKernelFactory, RawDataMixin
from robotorchan.models.standard.variational import (
    MixedSingleTaskVariationalGP,
    SingleTaskVariationalGP,
)


class JointHeteroskedasticSingleTaskGP(RawDataMixin, nn.Module):
    """Two-latent variational GP for input-dependent observation variance."""

    supports_mll = False

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        *,
        num_inducing: int = 32,
        noise_floor: float = 1e-6,
        num_mc_samples: int = 16,
        beta_response: float = 1.0,
        beta_noise: float = 1.0,
        covar_module: Kernel | None = None,
        noise_covar_module: Kernel | None = None,
    ) -> None:
        super().__init__()
        if train_Y.shape[-1] != 1:
            raise ValueError("train_Y must have a single output.")
        if noise_floor <= 0:
            raise ValueError("noise_floor must be positive.")
        if num_inducing < 1 or num_mc_samples < 1:
            raise ValueError("num_inducing and num_mc_samples must be positive.")
        if beta_response <= 0 or beta_noise <= 0:
            raise ValueError("beta_response and beta_noise must be positive.")

        self.noise_floor = float(noise_floor)
        self.num_mc_samples = int(num_mc_samples)
        self.beta_response = float(beta_response)
        self.beta_noise = float(beta_noise)
        inducing = min(int(num_inducing), torch.unique(train_X, dim=0).shape[-2])

        self.response_model = SingleTaskVariationalGP(
            train_X,
            train_Y,
            covar_module=covar_module,
            inducing_points=inducing,
            learn_inducing_points=False,
        )
        initial_variance = train_Y.var(unbiased=False).clamp_min(self.noise_floor)
        initial_log_noise = torch.full_like(train_Y, initial_variance.log().item())
        noise_mean = ConstantMean().to(train_X)
        noise_mean.initialize(constant=initial_variance.log())
        self.noise_model = SingleTaskVariationalGP(
            train_X,
            initial_log_noise,
            mean_module=noise_mean,
            covar_module=noise_covar_module,
            inducing_points=inducing,
            learn_inducing_points=False,
        )
        self._store_raw_tensor("train_X", train_X.detach().clone())
        self._store_raw_tensor("train_Y", train_Y.detach().clone())
        self._store_raw_tensor("train_Yvar", None)

    @property
    def num_outputs(self) -> int:
        """Number of response outputs."""
        return 1

    @property
    def raw_train_X(self) -> Tensor:
        """Caller-supplied training inputs."""
        value = self._get_raw_tensor("train_X")
        if value is None:
            raise RuntimeError("raw_train_X was unexpectedly stored as None.")
        return value

    @property
    def raw_train_Y(self) -> Tensor:
        """Caller-supplied training outcomes."""
        value = self._get_raw_tensor("train_Y")
        if value is None:
            raise RuntimeError("raw_train_Y was unexpectedly stored as None.")
        return value

    @property
    def raw_train_Yvar(self) -> None:
        """No externally supplied observation variance is required."""
        return None

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load both latent processes and clear derived variational caches."""
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.response_model.model.apply(clear_cache_hook)
        self.noise_model.model.apply(clear_cache_hook)
        return result

    def make_mll(self):
        """Reject exact/standard variational MLL construction for the joint objective."""
        raise RuntimeError("Use training_loss() for joint heteroskedastic inference.")

    def posterior(self, X: Tensor, **kwargs) -> GPyTorchPosterior:
        """Return the response-process posterior for BoTorch acquisitions."""
        self.response_model.model.apply(clear_cache_hook)
        return self.response_model.posterior(X, **kwargs)

    def noise_posterior(self, X: Tensor) -> GPyTorchPosterior:
        """Return the latent posterior over log observation variance."""
        self.noise_model.model.apply(clear_cache_hook)
        return self.noise_model.posterior(X)

    def predicted_noise(self, X: Tensor) -> Tensor:
        """Return posterior-mean observation variance."""
        posterior = self.noise_posterior(X)
        mean = posterior.mean
        variance = posterior.variance
        return torch.exp(mean + 0.5 * variance).clamp_min(self.noise_floor)

    def training_loss(self, *, num_mc_samples: int | None = None) -> Tensor:
        """Return a Monte Carlo negative ELBO for both latent processes."""
        samples = self.num_mc_samples if num_mc_samples is None else int(num_mc_samples)
        if samples < 1:
            raise ValueError("num_mc_samples must be positive.")

        X = self.raw_train_X
        Y = self.raw_train_Y.squeeze(-1)
        response_dist = self.response_model.model(X)
        noise_dist = self.noise_model.model(X)
        # Rao-Blackwellize the response Gaussian and integrate only log noise.
        # This avoids a singular joint sample covariance for repeated inputs.
        squared_error = (Y - response_dist.mean).square() + response_dist.variance
        standard_samples = torch.randn(
            (samples, *noise_dist.mean.shape), dtype=X.dtype, device=X.device
        )
        log_noise_samples = noise_dist.mean + noise_dist.variance.sqrt() * standard_samples
        log_variance = log_noise_samples.clamp_min(math.log(self.noise_floor))
        log_likelihood = -0.5 * (
            math.log(2 * math.pi) + log_variance + squared_error * (-log_variance).exp()
        )
        expected_log_likelihood = log_likelihood.mean(0).sum()

        response_kl = self.response_model.model.variational_strategy.kl_divergence().sum()
        noise_kl = self.noise_model.model.variational_strategy.kl_divergence().sum()
        return (
            -expected_log_likelihood + self.beta_response * response_kl + self.beta_noise * noise_kl
        ) / X.shape[-2]


class MixedJointHeteroskedasticSingleTaskGP(JointHeteroskedasticSingleTaskGP):
    """Joint heteroskedastic GP with native mixed covariance in both latent processes."""

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        *,
        cat_dims: list[int],
        num_inducing: int = 32,
        noise_floor: float = 1e-6,
        num_mc_samples: int = 16,
        beta_response: float = 1.0,
        beta_noise: float = 1.0,
        cont_kernel_factory: ContinuousKernelFactory | None = None,
        noise_cont_kernel_factory: ContinuousKernelFactory | None = None,
    ) -> None:
        nn.Module.__init__(self)
        if train_Y.shape[-1] != 1:
            raise ValueError("train_Y must have a single output.")
        if noise_floor <= 0:
            raise ValueError("noise_floor must be positive.")
        if num_inducing < 1 or num_mc_samples < 1:
            raise ValueError("num_inducing and num_mc_samples must be positive.")
        if beta_response <= 0 or beta_noise <= 0:
            raise ValueError("beta_response and beta_noise must be positive.")

        self.noise_floor = float(noise_floor)
        self.num_mc_samples = int(num_mc_samples)
        self.beta_response = float(beta_response)
        self.beta_noise = float(beta_noise)
        inducing = min(int(num_inducing), torch.unique(train_X, dim=0).shape[-2])
        self.response_model = MixedSingleTaskVariationalGP(
            train_X,
            train_Y,
            cat_dims=cat_dims,
            cont_kernel_factory=cont_kernel_factory,
            inducing_points=inducing,
            learn_inducing_points=False,
        )
        initial_variance = train_Y.var(unbiased=False).clamp_min(self.noise_floor)
        initial_log_noise = torch.full_like(train_Y, initial_variance.log().item())
        noise_mean = ConstantMean().to(train_X)
        noise_mean.initialize(constant=initial_variance.log())
        self.noise_model = MixedSingleTaskVariationalGP(
            train_X,
            initial_log_noise,
            mean_module=noise_mean,
            cat_dims=cat_dims,
            cont_kernel_factory=noise_cont_kernel_factory,
            inducing_points=inducing,
            learn_inducing_points=False,
        )
        self.cat_dims = self.response_model.cat_dims
        self._store_raw_tensor("train_X", train_X)
        self._store_raw_tensor("train_Y", train_Y)
        self._store_raw_tensor("train_Yvar", None)
