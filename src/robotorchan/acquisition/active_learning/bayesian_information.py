"""General likelihood Bayesian experimental design with fixed Monte Carlo draws."""

import math
from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.utils.transforms import concatenate_pending_points
from torch import Tensor
from torch.distributions import Distribution


class qBayesianInformationGain(AcquisitionFunction):
    """Estimate joint parameter EIG using nested MC or prior contrastive estimation.

    distribution_function(X, theta) must return a distribution with batch shape
    (*X.shape[:-2], len(theta)) and an event shape covering all joint observations.
    theta has shape (n, p). sample_function(distribution, base_samples) must
    return one observation per batch member, using fixed external randomness.
    The base samples have one leading row per outer parameter draw; their other
    dimensions are application-defined. Discrete samplers are not pathwise
    differentiable: use derivative-free optimization for these likelihoods.

    Supply independent outer and contrast samples from the current parameter
    posterior. PCE includes the generating draw in its evidence estimate;
    its lower-bound property holds in expectation for iid samples, not for
    each realized estimate. Pending points are included as joint observations.
    """

    def __init__(
        self,
        distribution_function: Callable[[Tensor, Tensor], Distribution],
        sample_function: Callable[[Distribution, Tensor], Tensor],
        outer_samples: Tensor,
        contrast_samples: Tensor,
        base_samples: Tensor,
        *,
        estimator: str = "nmc",
        X_pending: Tensor | None = None,
    ) -> None:
        super().__init__(model=None)
        if estimator not in ("nmc", "pce"):
            raise ValueError("Expected estimator nmc or pce.")
        if (
            outer_samples.ndim != 2
            or contrast_samples.ndim != 2
            or not outer_samples.numel()
            or not contrast_samples.numel()
            or outer_samples.shape[-1] != contrast_samples.shape[-1]
            or base_samples.ndim < 1
            or not base_samples.numel()
            or base_samples.shape[0] != outer_samples.shape[0]
        ):
            raise ValueError("Invalid outer, contrast or base sample dimensions.")
        for value in (outer_samples, contrast_samples, base_samples):
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError("Samples must be finite floating-point tensors.")
        self.distribution_function = distribution_function
        self.sample_function = sample_function
        self.estimator = estimator
        self.register_buffer("outer_samples", outer_samples.detach().clone())
        self.register_buffer("contrast_samples", contrast_samples.detach().clone())
        self.register_buffer("base_samples", base_samples.detach().clone())
        self.set_X_pending(X_pending)

    @concatenate_pending_points
    def forward(self, X: Tensor) -> Tensor:
        """Return information in nats for each design batch (..., q, d)."""
        outer = self.distribution_function(X, self.outer_samples.to(X))
        contrast = self.distribution_function(X, self.contrast_samples.to(X))
        batch = X.shape[:-2]
        n = self.outer_samples.shape[0]
        m = self.contrast_samples.shape[0]
        if (
            outer.batch_shape != (*batch, n)
            or contrast.batch_shape != (*batch, m)
            or outer.event_shape != contrast.event_shape
        ):
            raise ValueError("Distributions must have design and parameter batch axes.")
        y = self.sample_function(outer, self.base_samples.to(X))
        if y.shape != (*outer.batch_shape, *outer.event_shape):
            raise ValueError("Sampler must return one joint observation per outer batch member.")
        if not torch.isfinite(y).all():
            raise ValueError("Sampler returned nonfinite observations.")
        conditional = outer.log_prob(y)
        # Move the generating draw to a leading sample axis, then broadcast
        # over all contrast parameters. Keep the event axes intact.
        crossed = y.movedim(len(batch), 0).unsqueeze(1 + len(batch))
        log_density = contrast.log_prob(crossed)
        if conditional.shape != (*batch, n) or log_density.shape != (n, *batch, m):
            raise ValueError("Likelihood must reduce all joint observation event axes.")
        if not torch.isfinite(conditional).all():
            raise ValueError("Generating conditional log likelihood must be finite.")
        if torch.isnan(log_density).any() or torch.isposinf(log_density).any():
            raise ValueError("Invalid contrast log likelihood.")
        conditional = conditional.movedim(-1, 0)
        if self.estimator == "pce":
            log_density = torch.cat((log_density, conditional.unsqueeze(-1)), dim=-1)
            m += 1
        evidence = torch.logsumexp(log_density, dim=-1) - math.log(m)
        if not torch.isfinite(evidence).all():
            raise ValueError("Estimated evidence is zero; increase contrasts or use PCE.")
        return (conditional - evidence).mean(dim=0)
