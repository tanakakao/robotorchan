"""Paired microbenchmark for inter-point constraint residuals; no timing CI threshold."""

import json
import platform
import statistics
from time import perf_counter

import torch

from robotorchan.optim.constraints.evaluation import _linear_residual


def main() -> None:
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(17)
    rows = []
    for population, terms in ((4096, 128), (4096, 16), (128, 128), (4096, 512)):
        x = torch.rand(population, 8, 32, dtype=torch.double, generator=generator)
        i = torch.arange(terms)
        indices = torch.stack((i % 8, (i // 8) % 32), dim=-1)
        coefficients = torch.randn(terms, dtype=x.dtype, generator=generator)

        def reference(x=x, indices=indices, coefficients=coefficients):
            values = torch.stack([x[..., int(q), int(d)] for q, d in indices.tolist()], dim=-1)
            return (values * coefficients).sum(dim=-1)

        def current(x=x, indices=indices, coefficients=coefficients):
            return _linear_residual(x, (indices, coefficients, 0.0))

        torch.testing.assert_close(current(), reference())
        for _ in range(4):
            reference()
            current()
        timings = [[], []]
        functions = (reference, current)
        for repeat in range(25):
            order = (0, 1) if repeat % 2 == 0 else (1, 0)
            for index in order:
                start = perf_counter()
                functions[index]()
                timings[index].append(perf_counter() - start)
        rows.append(
            {
                "population": population,
                "terms": terms,
                "q": 8,
                "d": 32,
                "reference_seconds": timings[0],
                "current_seconds": timings[1],
                "reference_median_seconds": statistics.median(timings[0]),
                "current_median_seconds": statistics.median(timings[1]),
            }
        )
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "torch_version": torch.__version__,
                "device": "cpu",
                "dtype": "float64",
                "threads": torch.get_num_threads(),
                "seed": 17,
                "warmups": 4,
                "repeats": 25,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
