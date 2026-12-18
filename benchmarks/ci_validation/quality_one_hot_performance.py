"""Paired CPU benchmark for mixed-domain one-hot encoding."""

import json
import platform
import statistics
from time import perf_counter

import torch
from torch import Tensor

from robotorchan.models.base import CategoricalOneHotInputTransform


def reference(transform: CategoricalOneHotInputTransform, x: Tensor) -> Tensor:
    value_by_dim = dict(zip(transform.cat_dims, transform.category_values, strict=True))
    parts = []
    for dim in range(transform.raw_input_dim):
        if dim not in value_by_dim:
            parts.append(x[..., dim : dim + 1])
            continue
        values = value_by_dim[dim].to(x)
        shape = (1,) * (x.ndim - 1) + (values.numel(),)
        encoded = x[..., dim : dim + 1] == values.reshape(shape)
        if not torch.all(encoded.sum(dim=-1) == 1):
            raise ValueError("Invalid category")
        parts.append(encoded.to(dtype=x.dtype))
    return torch.cat(parts, dim=-1)


def current(transform: CategoricalOneHotInputTransform, x: Tensor) -> Tensor:
    return transform.transform(x)


def main() -> None:
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(17)
    rows = []
    workloads = (
        (4096, 64, (3, 31, 60)),
        (128, 512, (10, 250, 500)),
        (4096, 8, (1, 3, 6)),
        (128, 32, tuple(range(32))),
    )
    for n, d, dims in workloads:
        x = torch.rand(n, d, generator=generator, dtype=torch.double)
        for dim in dims:
            x[:, dim] = torch.randint(4, (n,), generator=generator).to(x)
        transform = CategoricalOneHotInputTransform(
            x, dims, categorical_values=dict.fromkeys(dims, (0, 1, 2, 3))
        )
        torch.testing.assert_close(reference(transform, x), current(transform, x), rtol=0, atol=0)
        functions = (reference, current)
        for _ in range(3):
            for function in functions:
                function(transform, x)
        times = [[], []]
        for repeat in range(15):
            order = (0, 1) if repeat % 2 == 0 else (1, 0)
            for index in order:
                start = perf_counter()
                functions[index](transform, x)
                times[index].append(perf_counter() - start)
        rows.append(
            {
                "n": n,
                "d": d,
                "categorical_dims": len(dims),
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
                "warmups": 3,
                "repeats": 15,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
