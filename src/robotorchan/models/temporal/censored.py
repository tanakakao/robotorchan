"""Variational scalar GP for exact, left-, right- and interval-censored data."""

import math

import torch
from gpytorch.kernels import Kernel
from gpytorch.utils.memoize import clear_cache_hook
from gpytorch.utils.quadrature import GaussHermiteQuadrature1D
from torch import Tensor

from robotorchan.models.base import (
    ContinuousKernelFactory,
    RawDataMixin,
    make_mixed_covar_module,
)
from robotorchan.models.robust.student_t import _RobustObservationFitMixin
from robotorchan.models.standard.variational import SingleTaskVariationalGP


def censored_gaussian_log_prob(
    latent: Tensor, lower: Tensor, upper: Tensor, scale: Tensor
) -> Tensor:
    """Gaussian log density for equal finite bounds, log mass otherwise.

    Infinite lower/upper bounds denote left/right censoring. Stable
    log-CDF differences use the tail with smaller cumulative probability.
    """
    exact = lower == upper
    left = torch.isneginf(lower)
    right = torch.isposinf(upper)
    lo = (torch.where(left, latent, lower) - latent) / scale
    hi = (torch.where(right, latent, upper) - latent) / scale
    # Safe dummy interval for non-interval branches avoids NaN gradients.
    interval = ~(exact | left | right)
    a = torch.where(interval, lo, -1.0)
    b = torch.where(interval, hi, 1.0)
    use_survival = a > 0
    high = torch.special.log_ndtr(torch.where(use_survival, -a, b))
    low = torch.special.log_ndtr(torch.where(use_survival, -b, a))
    difference = (low - high).clamp_max(-torch.finfo(latent.dtype).eps)
    log_mass = high + torch.log(-torch.expm1(difference))
    log_density = -0.5 * lo.square() - scale.log() - 0.5 * math.log(2 * math.pi)
    return torch.where(
        exact,
        log_density,
        torch.where(
            left,
            torch.special.log_ndtr(hi),
            torch.where(right, torch.special.log_ndtr(-lo), log_mass),
        ),
    )


class CensoredSingleTaskGP(_RobustObservationFitMixin, RawDataMixin, torch.nn.Module):
    """Latent GP with Gaussian censored-observation ELBO.

    Bounds are (n,1): equal finite bounds for exact data, (-inf,b) or
    (a,+inf) for one-sided censoring, finite a<b for interval observations.
    Known Gaussian measurement standard deviation is supplied in raw units.
    Posterior predictions describe the latent response, not clipped values.
    """

    supports_mll = False

    def __init__(
        self,
        train_X: Tensor,
        lower: Tensor,
        upper: Tensor,
        *,
        noise_scale: float,
        covar_module: Kernel | None = None,
        num_inducing: int = 32,
        cat_dims: list[int] | None = None,
        cont_kernel_factory: ContinuousKernelFactory | None = None,
    ) -> None:
        super().__init__()
        if (
            train_X.ndim != 2
            or not len(train_X)
            or lower.shape != (len(train_X), 1)
            or upper.shape != lower.shape
            or lower.dtype != train_X.dtype
            or upper.dtype != train_X.dtype
            or lower.device != train_X.device
            or upper.device != train_X.device
            or not torch.isfinite(train_X).all()
            or torch.isnan(lower).any()
            or torch.isnan(upper).any()
            or (lower > upper).any()
            or torch.isposinf(lower).any()
            or torch.isneginf(upper).any()
            or (torch.isneginf(lower) & torch.isposinf(upper)).any()
        ):
            raise ValueError("invalid observation bounds")
        if not math.isfinite(noise_scale) or noise_scale <= 0 or num_inducing < 1:
            raise ValueError("noise_scale and num_inducing must be positive")
        proxy = torch.where(
            torch.isfinite(lower) & torch.isfinite(upper),
            (lower + upper) / 2,
            torch.where(torch.isfinite(lower), lower, upper),
        )
        if cat_dims is not None:
            if covar_module is not None:
                raise ValueError("choose covar_module or cat_dims, not both")
            covar_module = make_mixed_covar_module(
                input_dim=train_X.shape[-1],
                cat_dims=cat_dims,
                cont_kernel_factory=cont_kernel_factory,
                batch_shape=torch.Size(),
            )
        elif cont_kernel_factory is not None:
            raise ValueError("cont_kernel_factory requires cat_dims")
        self.response_model = SingleTaskVariationalGP(
            train_X,
            proxy,
            covar_module=covar_module,
            inducing_points=min(num_inducing, len(train_X)),
        )
        self._store_raw_tensor("train_X", train_X.detach().clone())
        self._store_raw_tensor("train_Y", proxy.detach().clone())
        self._store_raw_tensor("train_Yvar", None)
        self.register_buffer("lower", lower.detach().clone())
        self.register_buffer("upper", upper.detach().clone())
        self.register_buffer("noise_scale", train_X.new_tensor(noise_scale))

    @property
    def raw_train_X(self) -> Tensor:
        return self._get_raw_tensor("train_X")

    @property
    def raw_train_Y(self) -> Tensor:
        """Initialization proxies only, not exact observed responses."""
        return self._get_raw_tensor("train_Y")

    @property
    def raw_train_Yvar(self) -> None:
        return None

    @property
    def batch_shape(self) -> torch.Size:
        return torch.Size()

    @property
    def num_outputs(self) -> int:
        return 1

    def training_loss(self) -> Tensor:
        X = self.raw_train_X
        latent = self.response_model.model(X)
        quadrature = GaussHermiteQuadrature1D(num_locs=32).to(X)
        expected = quadrature(
            lambda f: censored_gaussian_log_prob(
                f, self.lower.squeeze(-1), self.upper.squeeze(-1), self.noise_scale
            ),
            latent,
        ).sum()
        kl = self.response_model.model.variational_strategy.kl_divergence().sum()
        return (kl - expected) / len(X)

    def posterior(self, X: Tensor, **kwargs):
        """Return latent Gaussian posterior for native BO and AL."""
        if kwargs.get("observation_noise", False) is not False:
            raise ValueError("censored observation predictions are not Gaussian")
        self.response_model.model.apply(clear_cache_hook)
        return self.response_model.posterior(X, **kwargs)
