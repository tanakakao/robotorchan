"""Posterior sensitivity calibration against an analytic linear random function."""

import json
import math

import torch
from botorch.models.model import Model
from torch.distributions import Independent, Uniform

from robotorchan.sensitivity import posterior_sobol_indices


class LinearPosterior:
    def __init__(self, x):
        self.x = x
        self.mean = x.new_zeros((len(x), 1))

    def rsample(self, sample_shape):
        weights = torch.randn(*sample_shape, 2, dtype=self.x.dtype, device=self.x.device)
        return (weights @ self.x.mT).unsqueeze(-1)


class LinearModel(Model):
    @property
    def num_outputs(self):
        return 1

    def posterior(self, X, output_indices=None, observation_noise=False, posterior_transform=None):
        return LinearPosterior(X)


def run():
    law = Independent(
        Uniform(torch.zeros(2, dtype=torch.double), torch.ones(2, dtype=torch.double)), 1
    )
    # Squared independent Gaussian coefficients give Beta(1/2, 1/2) Sobol indices.
    rows = []
    for n in (32, 64, 128):
        for seed in range(16):
            result = posterior_sobol_indices(
                LinearModel().eval(), law, n, n_paths=512, n_replicates=4, seed=seed
            )
            for kind in ("first_order", "total_order"):
                interval = getattr(result, f"{kind}_interval")
                lower, upper = map(float, interval[:, 0])
                cdf_lower = 2 / math.pi * math.asin(math.sqrt(max(0, min(1, lower))))
                cdf_upper = 2 / math.pi * math.asin(math.sqrt(max(0, min(1, upper))))
                rows.append(
                    {
                        "n": n,
                        "seed": seed,
                        "kind": kind,
                        "mean_error": abs(float(getattr(result, f"{kind}_mean")[0]) - 0.5),
                        "interval_mass": cdf_upper - cdf_lower,
                        "lower": lower,
                        "upper": upper,
                        "integration_se": float(
                            getattr(result, f"{kind}_integration_se")[:, 0].mean()
                        ),
                        "posterior_std": float(getattr(result, f"{kind}_std")[0]),
                    }
                )
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
