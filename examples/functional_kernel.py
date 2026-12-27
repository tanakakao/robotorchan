"""Fit a scalar response GP from a process setting and a complete input profile."""

import torch
from gpytorch.kernels import RBFKernel, ScaleKernel

from robotorchan.functional import FunctionalKernel
from robotorchan.models import SingleTaskGP


def main() -> None:
    torch.manual_seed(17)
    grid = torch.linspace(0, 1, 33, dtype=torch.double)
    design = torch.quasirandom.SobolEngine(2, scramble=True, seed=17).draw(16).double()
    setting = design[:, :1]
    profiles = design[:, 1:] * torch.sin(torch.pi * grid)
    inputs = torch.cat((setting, profiles), dim=-1)
    response = setting + torch.trapezoid(profiles.square(), grid)[:, None]

    curve = FunctionalKernel(
        grid, derivative_scale=0.15, active_dims=list(range(1, inputs.size(-1)))
    )
    kernel = ScaleKernel(RBFKernel(active_dims=[0]) + curve)
    model = SingleTaskGP(inputs[:12], response[:12], covar_module=kernel)
    model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
    prediction = model.posterior(inputs[12:])
    rmse = (prediction.mean - response[12:]).square().mean().sqrt()
    print(f"Held-out RMSE on four profiles: {rmse.item():.6g}")


if __name__ == "__main__":
    main()
