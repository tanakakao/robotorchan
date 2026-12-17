"""Paired CPU benchmark for scalar particle Gaussian density evaluation."""

import json
import platform
import statistics
from time import perf_counter

import torch
from torch import Tensor
from torch.distributions import MultivariateNormal

from robotorchan.acquisition.active_learning.particle_information import (
    _scalar_gaussian_log_density,
)


def reference(means: Tensor, factor: Tensor, draws: Tensor) -> Tensor:
    distribution = MultivariateNormal(
        means.unsqueeze(-3).unsqueeze(-3),
        scale_tril=factor.unsqueeze(-4).unsqueeze(-4),
    )
    return distribution.log_prob(draws.unsqueeze(-2))


def main() -> None:
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(17)
    rows = []
    for batch, h, n in ((16, 8, 32), (16, 32, 64), (4, 64, 64), (1, 4, 16)):
        means = torch.randn(batch, h, 1, generator=generator, dtype=torch.double)
        factor = torch.rand(batch, h, 1, 1, generator=generator, dtype=means.dtype) + 0.3
        base = torch.randn(n, 1, generator=generator, dtype=means.dtype)
        draws = means.unsqueeze(-2) + base @ factor.mT
        functions = (reference, _scalar_gaussian_log_density)
        torch.testing.assert_close(
            functions[0](means, factor, draws), functions[1](means, factor, draws)
        )
        for _ in range(4):
            for function in functions:
                function(means, factor, draws)
        times = [[], []]
        for repeat in range(15):
            order = (0, 1) if repeat % 2 == 0 else (1, 0)
            for index in order:
                start = perf_counter()
                functions[index](means, factor, draws)
                times[index].append(perf_counter() - start)
        rows.append(
            {
                "batch": batch,
                "hypotheses": h,
                "samples": n,
                "reference_seconds": times[0],
                "current_seconds": times[1],
                "reference_median_seconds": statistics.median(times[0]),
                "current_median_seconds": statistics.median(times[1]),
            }
        )
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "torch_version": torch.__version__,
                "dtype": "float64",
                "device": "cpu",
                "threads": 1,
                "seed": 17,
                "warmups": 4,
                "repeats": 15,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
