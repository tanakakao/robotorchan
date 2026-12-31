"""Bounded spring stiffness with aligned and orthogonal discrepancies (JSON Lines)."""

import json
from time import perf_counter

import torch
from gpytorch.priors import NormalPrior
from scipy.stats import truncnorm

from robotorchan.inverse import make_physical_calibration
from robotorchan.physics import PhysicalParameter, SimulatorAdapter, calibration_identifiability
from robotorchan.physics.integral import trapezoid_weights


def reference(x, center, aligned):
    # Projecting onto x leaves the random slope intact and eliminates a constant offset.
    variance = 0.01 / x.square().sum().item() + (0.25 if aligned else 0.0)
    precision = 4 + 1 / variance
    mu = (4 * center + 1.2 / variance) / precision
    sd = precision**-0.5
    mean, var = truncnorm.stats(-mu / sd, (2 - mu) / sd, loc=mu, scale=sd, moments="mv")
    return x.new_tensor([mean, var])


def run(x, name, discrepancy, center):
    start = perf_counter()
    parameter = PhysicalParameter(
        x.new_tensor(1.0), trainable=True, lower=0, upper=2, prior=NormalPrior(center, 0.5)
    ).double()
    calls = 0

    def spring(row):
        nonlocal calls
        calls += 1
        return row[0] * row[1]

    target = make_physical_calibration(
        x,
        1.2 * x[:, 0],
        parameters=[parameter],
        physical_model=SimulatorAdapter(spring),
        discrepancy_covariance=discrepancy,
        noise_variance=0.01,
    )
    # The simulator is evaluation-only. Use the known differentiable law for this diagnostic.
    total = discrepancy(x, x, x.new_ones(1)) + target.noise_variance.diag()
    diagnostic = calibration_identifiability(lambda k: x[:, 0] * k, x.new_ones(1), covariance=total)
    exact = reference(x, center, name == "slope")
    moments = []
    for n, limit in ((513, 20), (1025, 25)):
        raw = torch.linspace(-limit, limit, n, dtype=x.dtype)
        log_mass = torch.stack([target(r[None]) for r in raw]) + trapezoid_weights(raw).log()
        weights = log_mass.softmax(0)
        stiffness = parameter.value_from_raw(raw)
        mean = weights @ stiffness
        values = torch.stack((mean, weights @ (stiffness - mean).square()))
        torch.testing.assert_close(values, exact, atol=1e-8, rtol=1e-6)
        moments.append(values)
    coarse, fine = moments
    torch.testing.assert_close(coarse, fine, atol=1e-8, rtol=1e-6)
    print(
        json.dumps(
            dict(
                discrepancy=name,
                prior_center=center,
                moments=fine.tolist(),
                abs_error=(fine - exact).abs().tolist(),
                refinement=(coarse - fine).abs().tolist(),
                sensitivity=diagnostic.singular_values.item(),
                calls=calls,
                seconds=perf_counter() - start,
            )
        )
    )
    return fine


if __name__ == "__main__":
    locations = torch.linspace(-1, 1, 5, dtype=torch.double)[:, None]
    for name, kernel in {
        "none": lambda x, z, t: x.new_zeros(len(x), len(z)),
        "slope": lambda x, z, t: 0.25 * x @ z.T,
        "offset": lambda x, z, t: x.new_full((len(x), len(z)), 0.125),
    }.items():
        low, high = [run(locations, name, kernel, center) for center in (0.5, 1.5)]
        print(json.dumps(dict(discrepancy=name, mean_shift=(high - low)[0].item())))
