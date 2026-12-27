"""Predict held-out curves with sparse coordinates or complete training profiles."""

import torch

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    coordinate_posterior,
    make_functional_output_gp,
)
from robotorchan.models import KroneckerMultiTaskGP


def signal(x, t):
    return x * torch.sin(torch.pi * t) + x.square() * torch.cos(2 * torch.pi * t)


def main():
    torch.manual_seed(17)
    x = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
    query = x.new_tensor([[0.27], [0.73]])
    grid = torch.linspace(0, 1, 33, dtype=x.dtype)
    truth = signal(query, grid)
    blocks = []
    for i, row in enumerate(x):
        t = torch.linspace(0, 1, 11 + i % 3, dtype=x.dtype).pow(1.2)
        mask = torch.ones(1, len(t), dtype=torch.bool)
        mask[0, 1 + i % 8] = False
        blocks.append(FunctionalData(t, signal(row[None], t), mask=mask))
    sparse = make_functional_output_gp(x, blocks)
    sparse.fit(optimizer_kwargs={"options": {"maxiter": 40}})
    posterior = coordinate_posterior(sparse, query, grid)
    print("Coordinate GP observed rows", sparse.raw_train_X.size(0))
    print("Coordinate RMSE", (posterior.mean - truth).square().mean().sqrt().item())

    # A separate complete-data experiment on a fixed grid.
    y = signal(x, grid)
    basis = FunctionalBasis.fit_fpca(grid, y, 2)
    independent = make_functional_output_gp(x, FunctionalData(grid, y), basis=basis)
    independent.fit(optimizer_kwargs={"options": {"maxiter": 40}})
    restored = independent.posterior(query)
    print("Independent RMSE", (restored.mean - truth).square().mean().sqrt().item())
    correlated = KroneckerMultiTaskGP(x, basis.transform(y), posterior_mode="exact")
    correlated.fit(optimizer_kwargs={"options": {"maxiter": 40}})
    latent = correlated.posterior(query)
    mean = basis.inverse_transform(latent.mean)
    draws = basis.inverse_transform(latent.rsample(torch.Size([128])))
    print("Correlated RMSE", (mean - truth).square().mean().sqrt().item())
    print("Joint curve draws", tuple(draws.shape))


if __name__ == "__main__":
    main()
