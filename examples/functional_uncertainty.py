"""Compare joint sampled moments with fixed-basis Gaussian predictions."""

import torch
from botorch.sampling.get_sampler import get_sampler

from robotorchan.functional import FunctionalBasis, curve_covariance
from robotorchan.models import KroneckerMultiTaskGP


def main() -> None:
    torch.manual_seed(17)
    x = torch.linspace(0, 1, 9, dtype=torch.double)[:, None]
    grid = torch.linspace(0, 1, 17, dtype=x.dtype)
    y = x * torch.sin(torch.pi * grid) + x.square() * torch.cos(2 * torch.pi * grid)
    basis = FunctionalBasis.fit_fpca(grid, y, 2)
    model = KroneckerMultiTaskGP(x, basis.transform(y), posterior_mode="exact")
    model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
    query = x.new_tensor([[0.31], [0.38]])
    with torch.no_grad():
        curves = basis.restore_posterior(model.posterior(query))
        covariance = curve_covariance(curves)
        sampler = get_sampler(curves, sample_shape=torch.Size([4096]), seed=17)
        draws = sampler(curves)
        empirical = torch.cov(draws.flatten(-2).T)
        print("Joint sample shape", tuple(draws.shape))
        print(
            "Relative covariance error",
            ((empirical - covariance).norm() / covariance.norm()).item(),
        )
        print("Cross-design covariance at midpoint", covariance[8, 25].item())
        # Independent instrument errors with a known standard deviation of 0.01.
        variance = torch.full_like(curves.mean, 0.01**2)
        measured = curve_covariance(curves, observation_variance=variance)
        print("Mean latent variance", covariance.diagonal().mean().item())
        print("Mean measurement variance", measured.diagonal().mean().item())


if __name__ == "__main__":
    main()
