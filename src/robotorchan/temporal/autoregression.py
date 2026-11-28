"""Observation-step nonlinear autoregression with explicit input availability."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.temporal.axis import validate_times


def _validate_lags(lags: Sequence[int], name: str, *, allow_empty: bool = False) -> None:
    if not lags and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    if any(type(lag) is not int or lag < 0 for lag in lags) or len(set(lags)) != len(lags):
        raise ValueError(f"{name} must contain unique nonnegative integers")


@dataclass(frozen=True)
class AutoregressiveData:
    """Features, multi-horizon targets and original row provenance.

    Y is flattened horizon-major, with all response channels per horizon.
    target_rows has shape (n, number of horizons). All horizons must be
    observed and finite. The caller must split by target availability.
    """

    X: Tensor
    Y: Tensor
    decision_rows: Tensor
    target_rows: Tensor


def autoregressive_features(
    times: Tensor,
    values: Tensor,
    *,
    response_lags: Sequence[int],
    exogenous: Tensor | None = None,
    exogenous_lags: Sequence[int] = (),
    series_ids: Tensor | None = None,
    available_times: Tensor | None = None,
    exogenous_available_times: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return target-free NAR/NARX features and decision row indices.

    Lags count observations within each series. Zero is the decision row.
    Response and exogenous blocks are lag-major, preserving caller order.
    Only finite, available inputs are used. Exogenous lag zero is permitted
    only when that value is known at decision time. No future inputs or
    targets are required. Rows are sorted by decision time, stably on ties.
    """
    validate_times(times)
    _validate_lags(response_lags, "response_lags")
    _validate_lags(exogenous_lags, "exogenous_lags", allow_empty=True)
    if (
        values.ndim != 2
        or len(values) != len(times)
        or values.device != times.device
        or not values.is_floating_point()
        or values.shape[1] == 0
    ):
        raise ValueError("values must be a floating (n, d) tensor on the time device")
    if (exogenous is None) != (not exogenous_lags):
        raise ValueError("exogenous and nonempty exogenous_lags must be supplied together")
    if exogenous is not None and (
        exogenous.ndim != 2
        or len(exogenous) != len(times)
        or exogenous.shape[1] == 0
        or exogenous.device != values.device
        or exogenous.dtype != values.dtype
    ):
        raise ValueError("exogenous must align with values in rows, dtype and device")
    ids = _ids(times, series_ids)
    available = _availability(times, available_times, response=True)
    if exogenous_available_times is not None and exogenous is None:
        raise ValueError("exogenous is required for exogenous availability")
    external_available = _availability(times, exogenous_available_times, response=False)
    lag_y = torch.tensor(response_lags, dtype=torch.long, device=times.device)
    lag_u = torch.tensor(exogenous_lags, dtype=torch.long, device=times.device)
    max_lag = max((*response_lags, *exogenous_lags))
    features, decisions = [], []
    for group in ids.unique():
        rows = (ids == group).nonzero(as_tuple=True)[0]
        if (times[rows[1:]] <= times[rows[:-1]]).any():
            raise ValueError("times must be strictly increasing within each series")
        for k in range(max_lag, len(rows)):
            decision = rows[k]
            history = rows[k - lag_y]
            if (available[history] > times[decision]).any():
                continue
            x = values[history].flatten()
            if exogenous is not None:
                external_rows = rows[k - lag_u]
                if (external_available[external_rows] > times[decision]).any():
                    continue
                x = torch.cat((x, exogenous[external_rows].flatten()))
            if torch.isfinite(x).all():
                features.append(x)
                decisions.append(decision)
    width = len(response_lags) * values.shape[1]
    if exogenous is not None:
        width += len(exogenous_lags) * exogenous.shape[1]
    if not features:
        return values.new_empty((0, width)), torch.empty(0, dtype=torch.long, device=times.device)
    decision_rows = torch.stack(decisions)
    order = torch.argsort(times[decision_rows], stable=True)
    return torch.stack(features)[order], decision_rows[order]


def autoregressive_rows(
    times: Tensor,
    values: Tensor,
    *,
    response_lags: Sequence[int],
    horizons: Sequence[int] = (1,),
    exogenous: Tensor | None = None,
    exogenous_lags: Sequence[int] = (),
    series_ids: Tensor | None = None,
    available_times: Tensor | None = None,
    exogenous_available_times: Tensor | None = None,
) -> AutoregressiveData:
    """Build supervised NAR/NARX rows using the target-free feature path.

    Horizons are positive observation steps, not durations. Targets may
    become available after the decision; use their availability to split
    training and evaluation. No future labels enter the feature matrix.
    """
    _validate_lags(horizons, "horizons")
    if 0 in horizons:
        raise ValueError("horizons must be positive")
    X, decisions = autoregressive_features(
        times,
        values,
        response_lags=response_lags,
        exogenous=exogenous,
        exogenous_lags=exogenous_lags,
        series_ids=series_ids,
        available_times=available_times,
        exogenous_available_times=exogenous_available_times,
    )
    ids = _ids(times, series_ids)
    target_map = torch.full((len(times), len(horizons)), -1, dtype=torch.long, device=times.device)
    steps = torch.tensor(horizons, dtype=torch.long, device=times.device)
    for group in ids.unique():
        rows = (ids == group).nonzero(as_tuple=True)[0]
        count = max(0, len(rows) - max(horizons))
        if count:
            positions = torch.arange(count, device=times.device)[:, None] + steps
            target_map[rows[:count]] = rows[positions]
    targets = target_map[decisions]
    valid = (targets >= 0).all(dim=-1)
    targets = targets[valid]
    Y = values[targets].flatten(start_dim=1)
    finite = torch.isfinite(Y).all(dim=-1)
    return AutoregressiveData(
        X[valid][finite], Y[finite], decisions[valid][finite], targets[finite]
    )


def _ids(times: Tensor, series_ids: Tensor | None) -> Tensor:
    if series_ids is None:
        return torch.zeros(len(times), dtype=torch.long, device=times.device)
    if series_ids.shape != times.shape or series_ids.device != times.device:
        raise ValueError("series_ids must align with times")
    if series_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("series_ids must be integers")
    return series_ids


def _availability(times: Tensor, supplied: Tensor | None, *, response: bool) -> Tensor:
    if supplied is None:
        return times
    validate_times(supplied)
    if supplied.shape != times.shape or supplied.device != times.device:
        raise ValueError("availability must align with times")
    if response and (supplied < times).any():
        raise ValueError("response availability cannot precede observation")
    return supplied
