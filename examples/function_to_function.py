"""First-order thermal response to a ramp with an initial temperature."""

import torch

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    coordinate_posterior,
    make_function_to_function_gp,
    pack_functional_inputs,
)


def main() -> None:
    torch.manual_seed(17)
    u = torch.linspace(0, 1, 17, dtype=torch.double).square()
    t = torch.linspace(0, 1, 25, dtype=torch.double)
    a, b, s = (
        torch.quasirandom.SobolEngine(3, scramble=True, seed=17).draw(24).double().split(1, -1)
    )
    tau = 0.25
    # tau*y' + y = a + b*t, y(0) = s. All quantities are dimensionless.
    profiles = a + b * u
    response = a + b * (t - tau) + (s - a + b * tau) * torch.exp(-t / tau)
    train = FunctionalData(u, profiles[:18])
    query = pack_functional_inputs(FunctionalData(u, profiles[18:]), s[18:])
    fixed = make_function_to_function_gp(
        train,
        FunctionalData(t, response[:18]),
        covariates=s[:18],
        input_basis=FunctionalBasis.piecewise_linear(u, u[[0, -1]]),
        output_basis=FunctionalBasis.fit_fpca(t, response[:18], 3),
    )
    fixed.fit(optimizer_kwargs={"options": {"maxiter": 45}})
    full = fixed.posterior(query)
    blocks = []
    for i in range(18):
        idx = [0, 2 + i % 3, 6 + i % 3, 11 + i % 3, 17 + i % 3, 24]
        blocks.append(FunctionalData(t[idx], response[i : i + 1, idx]))
    sparse = make_function_to_function_gp(train, blocks, covariates=s[:18])
    sparse.fit(optimizer_kwargs={"options": {"maxiter": 45}})
    partial = coordinate_posterior(sparse, query, t)
    for name, p in (("Basis", full), ("Coordinates", partial)):
        error = torch.trapezoid((p.mean - response[18:]).square(), t).mean().sqrt()
        print(
            name,
            "integrated RMSE",
            error.item(),
            "joint draws",
            tuple(p.rsample(torch.Size([16])).shape),
        )


if __name__ == "__main__":
    main()
