"""Predict a single-channel curve and score joint posterior draws."""

import torch
from torch import Tensor

from robotorchan.models import OutputPCAGP
from robotorchan.physics import trapezoid_weights


def utility(curves: Tensor, target: Tensor, grid: Tensor) -> Tensor:
    """Negative integrated squared error, preserving sample, batch and q axes."""
    if grid.ndim != 1 or target.shape != grid.shape or curves.shape[-1:] != grid.shape:
        raise ValueError("Expected curves [..., m] and target and grid [m].")
    return -((curves - target).square() * trapezoid_weights(grid)).sum(-1)


def response(x: Tensor, grid: Tensor) -> Tensor:
    """Two smooth modes with different dependence on the design variable."""
    return x * torch.sin(torch.pi * grid) + x.square() * torch.cos(2 * torch.pi * grid)


def predict(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Fit only on nine training designs and evaluate held-out designs."""
    grid = torch.linspace(0, 1, 33, dtype=x.dtype, device=x.device)
    train = grid[::4, None]
    model = OutputPCAGP(train, response(train, grid), n_components=2)
    model.fit(optimizer_kwargs={"options": {"maxiter": 25}})
    posterior = model.posterior(x)
    draws = posterior.rsample(torch.Size([256]))
    target = response(x.new_tensor([0.35]), grid)
    return posterior.mean, posterior.variance, utility(draws, target, grid)


if __name__ == "__main__":
    torch.manual_seed(17)
    candidates = torch.tensor([[0.34], [0.81]], dtype=torch.double)
    mean, variance, scores = predict(candidates)
    print("Expected utility", scores.mean(0).detach().tolist())
    print("Selected design", candidates[scores.mean(0).argmax()].item())
