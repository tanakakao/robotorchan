"""Choose entire experiments, single spectral readings and input ramps."""

import torch

from robotorchan.acquisition.active_learning.functional import qFunctionalVariance
from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    make_functional_input_gp,
    make_functional_output_gp,
)
from robotorchan.optim import optimize_acqf, optimize_profile_acqf


def main() -> None:
    torch.manual_seed(17)
    t = torch.linspace(0, 1, 7, dtype=torch.double)
    x = t[::2, None]
    y = torch.sin(3 * x + t) + x * t
    ref = torch.linspace(0, 1, 11, dtype=t.dtype)[:, None]
    basis = FunctionalBasis.fit_fpca(t, y, 2)
    model = make_functional_output_gp(x, FunctionalData(t, y), basis=basis)
    model.fit(optimizer_kwargs={"options": {"maxiter": 25}})
    for population in (None, ref):
        acq = qFunctionalVariance(model, t, reference_points=population, noise_variance=0.01)
        design, score = optimize_acqf(
            acq, t.new_tensor([[0], [1]]), q=1, num_restarts=2, raw_samples=16
        )
        print("Local" if population is None else "Global", design.item(), score.item())

    # Reveal just one selected measurement per iteration.
    observed = torch.zeros_like(y, dtype=torch.bool)
    observed[:, ::3] = True
    cost = 1 + t
    for _ in range(2):
        data = FunctionalData(t, y.masked_fill(~observed, torch.nan), mask=observed.clone())
        sensor = make_functional_output_gp(x, data)
        sensor.fit(optimizer_kwargs={"options": {"maxiter": 25}})
        partial = qFunctionalVariance(
            sensor, t, coordinates=True, reference_points=ref, noise_variance=0.01, cost=cost
        )
        with torch.no_grad():
            scores = partial.measurement_scores(x, observed=observed)
        i, j = divmod(int(scores.argmax()), len(t))
        observed[i, j] = True
        print("Reading", x[i].item(), t[j].item(), y[i, j].item(), "cost", cost[j].item())

    # Select a new ramp to learn the scalar response over a population of ramps.
    ramp = FunctionalBasis.piecewise_linear(t, t[[0, -1]])
    endpoints = torch.quasirandom.SobolEngine(2, scramble=True, seed=17).draw(20).double()
    profiles = ramp.inverse_transform(endpoints)
    response = profiles[:8].square().mean(-1, keepdim=True)
    scalar = make_functional_input_gp(FunctionalData(t, profiles[:8]), response)
    scalar.fit(optimizer_kwargs={"options": {"maxiter": 25}})
    query = qFunctionalVariance(scalar, reference_points=profiles[8:], noise_variance=0.01)
    bounds = t.new_tensor([[0, 0], [1, 1]])
    result = optimize_profile_acqf(query, bounds, ramp, num_restarts=2, raw_samples=16)
    print("Ramp endpoints", result.metadata["coefficients"].tolist())


if __name__ == "__main__":
    main()
