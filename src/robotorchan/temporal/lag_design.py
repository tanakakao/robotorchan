"""Distributed lag projections and common-fold lag model selection."""

from collections.abc import Callable, Mapping, Sequence

import torch
from torch import Tensor

from robotorchan.temporal.autoregression import AutoregressiveData
from robotorchan.temporal.split import rolling_origin_splits


def distributed_lag_features(history: Tensor, basis: Tensor) -> Tensor:
    """Project lag histories onto a fixed basis without mixing channels.

    history has shape (..., lags, channels), basis (lags, components).
    Output is (..., components * channels), component-major. The basis
    is caller supplied: it can encode averages, decay, polynomial or
    spline weights. It is not fitted or normalized implicitly.
    """
    if history.ndim < 2 or basis.ndim != 2 or history.shape[-2] != basis.shape[0]:
        raise ValueError("history and basis must have compatible lag dimensions")
    if not history.is_floating_point() or basis.dtype != history.dtype:
        raise ValueError("history and basis must have the same floating dtype")
    if basis.device != history.device or not basis.numel():
        raise ValueError("basis must be nonempty and on the history device")
    if not torch.isfinite(history).all() or not torch.isfinite(basis).all():
        raise ValueError("history and basis must be finite")
    projected = torch.einsum("...lc,lb->...bc", history, basis)
    return projected.flatten(start_dim=-2)


def score_lag_candidates(
    candidates: Mapping[str, AutoregressiveData],
    times: Tensor,
    *,
    predict: Callable[[Tensor, Tensor, Tensor], Tensor],
    origins: Sequence[float],
    test_duration: float,
    available_times: Tensor | None = None,
    gap: float = 0.0,
) -> dict[str, float]:
    """Rank candidate feature designs by mean fold MSE on identical rows.

    The predictor must fit a fresh model using only its first two arguments
    and return predictions for the third. It owns any fitted preprocessing.
    Every candidate must use identical target horizons and values on shared
    decision rows. All candidates use the intersection of valid decisions,
    and each training fold excludes labels unavailable at its cutoff.
    Returns scores, not an unbiased estimate of the selected model's risk.
    Reserve an outer test period for that purpose.
    """
    if not candidates:
        raise ValueError("at least one lag candidate is required")
    common = None
    row_maps = {}
    for name, data in candidates.items():
        rows = data.decision_rows.tolist()
        if len(rows) != len(set(rows)):
            raise ValueError("decision rows must be unique")
        row_maps[name] = {row: i for i, row in enumerate(rows)}
        common = set(rows) if common is None else common.intersection(rows)
    if not common:
        raise ValueError("lag candidates have no common decision rows")
    decisions = sorted(common)
    aligned = {}
    for name, data in candidates.items():
        idx = data.decision_rows.new_tensor([row_maps[name][row] for row in decisions])
        aligned[name] = AutoregressiveData(
            data.X[idx], data.Y[idx], data.decision_rows[idx], data.target_rows[idx]
        )
    first = next(iter(aligned.values()))
    for data in aligned.values():
        if not torch.equal(data.target_rows, first.target_rows) or not torch.equal(data.Y, first.Y):
            raise ValueError("lag candidates must share identical targets")
    target_times = times[first.target_rows].amax(dim=-1)
    available = times if available_times is None else available_times
    folds = list(
        rolling_origin_splits(
            times[first.decision_rows],
            target_times,
            origins=origins,
            test_duration=test_duration,
            label_available_times=available[first.target_rows].amax(dim=-1),
            gap=gap,
        )
    )
    scores = {}
    for name, data in aligned.items():
        losses = []
        for train, test in folds:
            prediction = predict(data.X[train], data.Y[train], data.X[test])
            if prediction.shape != data.Y[test].shape or not torch.isfinite(prediction).all():
                raise ValueError("predict must return finite predictions matching target shape")
            losses.append((prediction - data.Y[test]).square().mean().detach())
        scores[name] = torch.stack(losses).mean().item()
    return scores
