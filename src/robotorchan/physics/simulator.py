"""Evaluation-only adapter for external deterministic physical simulators."""

from collections.abc import Callable

import torch
from torch import Tensor


class SimulatorAdapter:
    """Evaluate a non-differentiable simulator at physical input points.

    The callback receives a detached CPU tensor of shape (d,) and returns one
    scalar. This is intentionally not a callable GP mean or acquisition.
    """

    def __init__(self, evaluate_point: Callable[[Tensor], float | Tensor]) -> None:
        self._evaluate_point = evaluate_point

    def evaluate(self, x: Tensor) -> Tensor:
        """Return physical outputs with shape (..., n, 1)."""
        if x.ndim < 2 or x.shape[-1] == 0 or not x.is_floating_point():
            raise ValueError("Expected floating point inputs with shape (..., n, d).")
        if x.requires_grad:
            raise ValueError("External simulator evaluation does not support autograd.")
        if not torch.isfinite(x).all():
            raise ValueError("Simulator inputs must be finite.")
        values = []
        with torch.no_grad():
            for point in x.detach().cpu().reshape(-1, x.shape[-1]):
                value = torch.as_tensor(self._evaluate_point(point.clone())).to(x)
                if value.ndim != 0 or not torch.isfinite(value):
                    raise ValueError("Simulator must return a finite scalar per point.")
                values.append(value)
        if not values:
            return x.new_empty((*x.shape[:-1], 1))
        return torch.stack(values).reshape(*x.shape[:-1], 1)
