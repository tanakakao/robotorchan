"""Goal-oriented active learning for linearized scalar posterior functionals."""

from __future__ import annotations

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.utils.transforms import t_batch_mode_transform
from torch import Tensor


class FunctionalVarianceReduction(AcquisitionFunction):
    """One-step variance reduction for a weighted latent GP functional.

    For fixed integration points and coefficients, the target is a linear
    combination of latent values. For nonlinear targets, coefficients may
    represent a frozen first-order linearization. Only q=1 is supported.
    The candidate observation uses the model's native observation noise.
    """

    def __init__(self, model: Model, points: Tensor, coefficients: Tensor) -> None:
        super().__init__(model=model)
        if model.training or model.num_outputs != 1:
            raise ValueError("Require an evaluation-mode scalar model.")
        if (
            points.ndim != 2
            or points.shape[0] < 2
            or points.shape[1] < 1
            or coefficients.shape != (len(points),)
            or not points.is_floating_point()
            or not torch.isfinite(points).all()
            or not torch.isfinite(coefficients).all()
        ):
            raise ValueError("Require finite integration points and one coefficient per point.")
        self.register_buffer("points", points.detach().clone())
        self.register_buffer("coefficients", coefficients.detach().to(points).clone())

    @t_batch_mode_transform(expected_q=1)
    def forward(self, X: Tensor) -> Tensor:
        """Return squared target/candidate covariance divided by noisy variance."""
        points = self.points.expand(*X.shape[:-2], *self.points.shape)
        joint = self.model.posterior(torch.cat((points, X), dim=-2), observation_noise=False)
        observed = self.model.posterior(X, observation_noise=True)
        if type(joint) is not GPyTorchPosterior or type(observed) is not GPyTorchPosterior:
            raise ValueError("Require Gaussian posteriors.")
        covariance = joint.distribution.covariance_matrix[..., :-1, -1]
        variance = observed.variance.squeeze(-1).squeeze(-1)
        if not torch.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError("Candidate observation variance must be finite and positive.")
        return (covariance * self.coefficients).sum(dim=-1).square() / variance


def smooth_risk_coefficients(mean: Tensor, threshold: float, bandwidth: float) -> Tensor:
    """Linearize the equally weighted probit-smoothed upper exceedance functional."""
    if mean.ndim != 1 or mean.numel() < 2 or not torch.isfinite(mean).all():
        raise ValueError("Require finite scalar means at integration points.")
    if not 0 < bandwidth < float("inf") or not abs(threshold) < float("inf"):
        raise ValueError("Require finite threshold and positive finite bandwidth.")
    z = (mean.detach() - threshold) / bandwidth
    return torch.exp(-0.5 * z.square()) / ((2 * torch.pi) ** 0.5 * bandwidth * len(mean))


def sobol_first_order_coefficients(a: Tensor, b: Tensor, mixed: Tensor) -> Tensor:
    """Linearize a centered Saltelli first-order estimate in A, B, mixed order.

    The three vectors must use a common pick-freeze design for one coordinate.
    This is a local delta-method approximation, not exact Sobol uncertainty.
    """
    if a.ndim != 1 or a.numel() < 2 or b.shape != a.shape or mixed.shape != a.shape:
        raise ValueError("Require three equally sized one-dimensional response vectors.")
    with torch.enable_grad():
        y = torch.cat((a, b, mixed)).detach().requires_grad_(True)
        aa, bb, cc = y.chunk(3)
        pooled = torch.cat((aa, bb))
        variance = pooled.var(unbiased=False)
        if not torch.isfinite(y).all() or variance <= 0:
            raise ValueError("Require finite responses and positive variance.")
        estimate = ((bb - pooled.mean()) * (cc - aa)).mean() / variance
        return torch.autograd.grad(estimate, y)[0].detach()
