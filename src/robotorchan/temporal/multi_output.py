"""Observed-entry representations for asynchronous multivariate time series."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TemporalTaskData:
    """Long-format data with provenance in the original time/task table."""

    X: Tensor
    Y: Tensor
    Yvar: Tensor | None
    rows: Tensor
    tasks: Tensor


def temporal_task_rows(
    X: Tensor, Y: Tensor, *, Yvar: Tensor | None = None
) -> TemporalTaskData:
    """Convert a partially observed n-by-m table to native multitask GP rows.

    X contains time and optional spatial/design coordinates. The final
    column of the returned X is the zero-based task index. NaN outcomes
    are missing, not imputed. Output order is row-major. Noise is required
    to be finite and positive only for observed entries.
    """
    if (
        X.ndim != 2
        or Y.ndim != 2
        or len(X) != len(Y)
        or not len(X)
        or not X.shape[1]
        or not Y.shape[1]
        or not X.is_floating_point()
        or X.dtype != Y.dtype
        or X.device != Y.device
        or not torch.isfinite(X).all()
        or torch.isinf(Y).any()
    ):
        raise ValueError("X and Y must be aligned floating matrices; only Y may contain NaN")
    observed = torch.isfinite(Y)
    rows, tasks = observed.nonzero(as_tuple=True)
    if not rows.numel():
        raise ValueError("at least one observed outcome is required")
    noise = None
    if Yvar is not None:
        if Yvar.shape != Y.shape or Yvar.dtype != Y.dtype or Yvar.device != Y.device:
            raise ValueError("Yvar must match Y shape, dtype and device")
        noise = Yvar[rows, tasks].unsqueeze(-1)
        if not torch.isfinite(noise).all() or (noise <= 0).any():
            raise ValueError("observed noise variances must be finite and positive")
    design = torch.cat((X[rows], tasks.to(X).unsqueeze(-1)), dim=-1)
    return TemporalTaskData(design, Y[rows, tasks].unsqueeze(-1), noise, rows, tasks)


def asynchronous_task_rows(
    X_by_task: list[Tensor],
    Y_by_task: list[Tensor],
    *,
    Yvar_by_task: list[Tensor] | None = None,
) -> TemporalTaskData:
    """Stack separate observation schedules without interpolation or alignment.

    Each X is (n_task, d); each Y is (n_task, 1). Rows refer to the
    original within-task row. Tasks are zero-based list positions.
    """
    if not X_by_task or len(X_by_task) != len(Y_by_task):
        raise ValueError("X and Y task lists must be nonempty and aligned")
    if Yvar_by_task is not None and len(Yvar_by_task) != len(X_by_task):
        raise ValueError("noise task list must align with X")
    reference = X_by_task[0]
    designs, outcomes, noises, rows, tasks = [], [], [], [], []
    for task, (X, Y) in enumerate(zip(X_by_task, Y_by_task, strict=True)):
        if (
            X.ndim != 2
            or reference.ndim != 2
            or X.shape[1] != reference.shape[1]
            or X.dtype != reference.dtype
            or X.device != reference.device
            or Y.shape != (len(X), 1)
            or Y.dtype != X.dtype
            or Y.device != X.device
            or not torch.isfinite(X).all()
            or torch.isinf(Y).any()
            or not X.is_floating_point()
        ):
            raise ValueError("each task must contain aligned X and single-column Y")
        noise = None if Yvar_by_task is None else Yvar_by_task[task]
        if noise is not None and (
            noise.shape != Y.shape or noise.dtype != Y.dtype or noise.device != Y.device
        ):
            raise ValueError("task noise must match its outcome tensor")
        if not torch.isfinite(Y).any():
            continue
        data = temporal_task_rows(X, Y, Yvar=noise)
        design = torch.cat((data.X[:, :-1], data.X[:, -1:] + task), dim=-1)
        designs.append(design)
        outcomes.append(data.Y)
        rows.append(data.rows)
        tasks.append(data.tasks + task)
        if data.Yvar is not None:
            noises.append(data.Yvar)
    if not designs:
        raise ValueError("at least one observed outcome is required")
    return TemporalTaskData(
        torch.cat(designs),
        torch.cat(outcomes),
        torch.cat(noises) if noises else None,
        torch.cat(rows),
        torch.cat(tasks),
    )
