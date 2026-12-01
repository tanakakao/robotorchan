"""Gaussian information gain about a specified temporal prediction domain."""

import math

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from botorch.utils.transforms import t_batch_mode_transform
from torch import Tensor


class TemporalIntegratedVarianceReduction(AcquisitionFunction):
    """Expected reduction of latent marginal variance over a reference grid.

    Reference rows may span future times and contexts. Candidate rows represent
    noisy scalar Gaussian observations. Joint q conditioning accounts for
    redundancy; the reference weights define the prediction domain.
    """

    def __init__(
        self,
        model: Model,
        reference_X: Tensor,
        *,
        observation_variance: float,
        weights: Tensor | None = None,
    ) -> None:
        super().__init__(model=model)
        if (
            model.num_outputs != 1
            or reference_X.ndim != 2
            or not len(reference_X)
            or not reference_X.is_floating_point()
            or not torch.isfinite(reference_X).all()
            or not math.isfinite(observation_variance)
            or observation_variance <= 0
        ):
            raise ValueError("Expected scalar Gaussian model, finite reference and positive noise")
        if weights is None:
            weights = reference_X.new_ones(len(reference_X))
        if (
            weights.shape != (len(reference_X),)
            or weights.dtype != reference_X.dtype
            or weights.device != reference_X.device
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise ValueError("Expected aligned nonnegative reference weights with positive mass")
        weights = weights / weights.max()
        self.register_buffer("reference_X", reference_X.detach().clone())
        self.register_buffer("weights", (weights / weights.sum()).detach().clone())
        self.register_buffer("noise", reference_X.new_tensor(observation_variance))

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        if X.shape[-1] != self.reference_X.shape[-1]:
            raise ValueError("Candidate and reference dimensions must agree")
        q = X.shape[-2]
        reference = self.reference_X.to(X).expand(*X.shape[:-2], -1, -1)
        posterior = self.model.posterior(torch.cat((X, reference), dim=-2))
        covariance = posterior.mvn.covariance_matrix
        observed = covariance[..., :q, :q]
        eye = torch.eye(q, dtype=X.dtype, device=X.device)
        factor = torch.linalg.cholesky(observed + self.noise.to(X) * eye)
        cross = covariance[..., :q, q:]
        solved = torch.linalg.solve_triangular(factor, cross, upper=False)
        reduction = solved.square().sum(dim=-2)
        return (reduction * self.weights.to(X)).sum(dim=-1)
