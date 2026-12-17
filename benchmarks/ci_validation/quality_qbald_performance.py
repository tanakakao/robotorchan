"""Paired benchmark of exact conditional label enumeration in qBALD."""

import json
import platform
import statistics
from time import perf_counter

import torch
from torch import Tensor

from robotorchan.acquisition.active_learning.classification import _joint_label_probabilities


def reference(samples: Tensor) -> Tensor:
    q, classes = samples.shape[-2:]
    labels = torch.cartesian_prod(
        *[torch.arange(classes, device=samples.device) for _ in range(q)]
    ).reshape(-1, q)
    index = labels.reshape(*((1,) * (samples.ndim - 2)), labels.shape[0], q, 1)
    selected = (
        samples.unsqueeze(-3)
        .expand(*samples.shape[:-2], labels.shape[0], q, classes)
        .gather(-1, index.expand(*samples.shape[:-2], labels.shape[0], q, 1))
        .squeeze(-1)
    )
    return selected.prod(dim=-1)


def main() -> None:
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(17)
    rows = []
    for batch, q, classes in ((64, 8, 2), (256, 4, 3), (16, 2, 2), (64, 1, 2), (64, 4, 4)):
        samples = torch.rand(32, batch, q, classes, generator=generator, dtype=torch.double)
        samples = samples / samples.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(reference(samples), _joint_label_probabilities(samples))
        functions = (reference, _joint_label_probabilities)
        for _ in range(3):
            for function in functions:
                function(samples)
        times = [[], []]
        for repeat in range(15):
            order = (0, 1) if repeat % 2 == 0 else (1, 0)
            for index in order:
                start = perf_counter()
                functions[index](samples)
                times[index].append(perf_counter() - start)
        rows.append(
            {
                "batch": batch,
                "q": q,
                "classes": classes,
                "reference_seconds": times[0],
                "current_seconds": times[1],
                "reference_median_seconds": statistics.median(times[0]),
                "current_median_seconds": statistics.median(times[1]),
                "reference_selected_elements": 32 * batch * classes**q * q,
                "current_joint_elements": 32 * batch * classes**q,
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
                "sample_count": 32,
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
