"""Predict an integral response and propose a profile via native BoTorch LogEI."""

import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.optim import optimize_acqf

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    make_functional_input_gp,
    pack_functional_inputs,
)


def main() -> None:
    torch.manual_seed(17)
    grid = torch.linspace(0, 1, 33, dtype=torch.double)
    basis = FunctionalBasis.piecewise_linear(grid, grid[[0, -1]])
    design = torch.quasirandom.SobolEngine(3, scramble=True, seed=17).draw(24).double()
    setting, endpoints = design[:, :1], design[:, 1:]
    profiles = FunctionalData(grid, basis.inverse_transform(endpoints))
    # Exact integral of a linear profile plus a scalar process effect.
    response = endpoints.mean(-1, keepdim=True) + 0.4 * setting
    train = FunctionalData(grid, profiles.values[:18])
    direct = make_functional_input_gp(train, response[:18], covariates=setting[:18])
    reduced = make_functional_input_gp(
        endpoints[:18], response[:18], gram=basis.gram, covariates=setting[:18]
    )
    for name, model, values in (
        ("Grid", direct, profiles.values[18:]),
        ("Basis", reduced, endpoints[18:]),
    ):
        model.fit(optimizer_kwargs={"options": {"maxiter": 50}})
        posterior = model.posterior(pack_functional_inputs(values, setting[18:]))
        rmse = (posterior.mean - response[18:]).square().mean().sqrt()
        sd = posterior.variance.sqrt().mean().item()
        print(f"{name} RMSE {rmse.item():.6g}, mean latent SD {sd:.6g}")

    # The first column is the setting. The other two are profile endpoints.
    candidate, _ = optimize_acqf(
        LogExpectedImprovement(reduced, best_f=response[:18].max()),
        bounds=grid.new_tensor([[0, 0, 0], [1, 1, 1]]),
        q=1,
        num_restarts=4,
        raw_samples=64,
    )
    curve = basis.inverse_transform(candidate[:, 1:])
    print("Proposed setting and endpoints", candidate.tolist())
    print("Decoded integral", torch.trapezoid(curve, grid).item())

    # A separate example with two sensors and a material grade.
    channels = torch.stack((profiles.values[..., 0], endpoints[:, :1] * grid.square()), -1)
    grade = (torch.arange(24) % 2).to(setting).unsqueeze(-1)
    covariates = torch.cat((setting, grade), -1)
    target = response + 0.2 * grade + endpoints[:, :1] / 3
    mixed = make_functional_input_gp(
        FunctionalData(grid, channels[:18]), target[:18], covariates=covariates[:18], cat_dims=[1]
    )
    mixed.fit(optimizer_kwargs={"options": {"maxiter": 50}})
    prediction = mixed.posterior(pack_functional_inputs(channels[18:], covariates[18:]))
    print("Mixed RMSE", (prediction.mean - target[18:]).square().mean().sqrt().item())


if __name__ == "__main__":
    main()
