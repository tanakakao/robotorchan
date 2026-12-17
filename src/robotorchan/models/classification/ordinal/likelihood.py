"""Ordered-probit likelihood for ordinal Gaussian process classification."""

from __future__ import annotations

import torch
from gpytorch.likelihoods import Likelihood
from gpytorch.utils.quadrature import GaussHermiteQuadrature1D
from torch import Tensor, nn
from torch.distributions import Categorical
from torch.nn import functional as F


def _ordered_probit_log_probabilities(z: Tensor) -> Tensor:
    """Compute log masses between standardized Gaussian cutpoints."""
    lower, upper = z[..., :-1], z[..., 1:]
    # Reflect positive-tail intervals before evaluating the CDF difference.
    # Select arguments first so unused branches cannot produce NaN gradients.
    reflect = lower > 0
    a = torch.where(reflect, -lower, upper)
    b = torch.where(reflect, -upper, lower)
    log_a = torch.special.log_ndtr(a)
    log_b = torch.special.log_ndtr(b)
    middle = log_a + (-torch.expm1(log_b - log_a)).log()
    return torch.cat(
        (
            torch.special.log_ndtr(z[..., :1]),
            middle,
            torch.special.log_ndtr(-z[..., -1:]),
        ),
        dim=-1,
    )


class OrderedProbitLikelihood(Likelihood):
    """Ordered-probit observation model with strictly increasing cutpoints.

    The first cutpoint is fixed to zero to remove the latent-location
    ambiguity. Remaining cutpoints are cumulative positive increments.
    """

    def __init__(self, num_classes: int) -> None:
        if num_classes < 3:
            raise ValueError("num_classes must be at least 3.")
        super().__init__()
        self.num_classes = num_classes
        self.raw_increments = nn.Parameter(torch.zeros(num_classes - 2))
        self.quadrature = GaussHermiteQuadrature1D(num_locs=20)

    @property
    def thresholds(self) -> Tensor:
        increments = F.softplus(self.raw_increments) + 1e-4
        zero = increments.new_zeros(1)
        return torch.cat((zero, increments.cumsum(dim=0)))

    def class_probabilities(self, latent: Tensor) -> Tensor:
        """Map latent values of shape [...] to ordinal probabilities [..., C]."""
        z = self.thresholds - latent.unsqueeze(-1)
        return _ordered_probit_log_probabilities(z).softmax(dim=-1)

    def _class_log_probabilities(self, latent: Tensor) -> Tensor:
        """Log masses for the observation likelihood, before quadrature."""
        z = self.thresholds - latent.unsqueeze(-1)
        return _ordered_probit_log_probabilities(z)

    def forward(self, function_samples: Tensor, **kwargs: object) -> Categorical:
        return Categorical(probs=self.class_probabilities(function_samples))

    def expected_log_prob(
        self, target: Tensor, input: object, *params: object, **kwargs: object
    ) -> Tensor:
        """Evaluate expected ordinal log likelihood by Gaussian quadrature."""
        labels = target.long()

        def log_probability(latent: Tensor) -> Tensor:
            log_probabilities = self._class_log_probabilities(latent)
            expanded = labels.expand(log_probabilities.shape[:-1])
            return log_probabilities.gather(-1, expanded.unsqueeze(-1)).squeeze(-1)

        return self.quadrature(log_probability, input)
