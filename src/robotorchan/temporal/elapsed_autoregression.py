"""Elapsed-time autoregression with explicit exact observed target alignment."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from robotorchan.temporal.autoregression import AutoregressiveData
from robotorchan.temporal.axis import validate_times
from robotorchan.temporal.elapsed import elapsed_lag_features, forecast_times


def elapsed_autoregressive_features(
    times: Tensor,
    values: Tensor,
    decision_times: Tensor,
    *,
    response_lags: Sequence[float],
    exogenous: Tensor | None = None,
    exogenous_times: Tensor | None = None,
    exogenous_lags: Sequence[float] = (),
    available_times: Tensor | None = None,
    exogenous_available_times: Tensor | None = None,
    max_age: float | None = None,
) -> tuple[Tensor, Tensor]:
    """As-of NARX for one series, with independently sampled exogenous history.

    Both lag blocks use the latest finite available observation at or
    before each requested lag time. max_age applies to both blocks.
    Exogenous history timestamps may differ from response timestamps.
    Exogenous availability may precede its timestamp for known schedules.
    Decision rows with incomplete history are omitted.
    """
    if (exogenous is None) != (not exogenous_lags):
        raise ValueError("exogenous and nonempty exogenous_lags must be supplied together")
    if exogenous is None and (exogenous_times is not None or exogenous_available_times is not None):
        raise ValueError("exogenous is required for exogenous times and availability")
    response, rows = elapsed_lag_features(
        times,
        values,
        decision_times,
        lags=response_lags,
        available_times=available_times,
        max_age=max_age,
    )
    if exogenous is None:
        return response, rows
    if exogenous.dtype != values.dtype or exogenous.device != values.device:
        raise ValueError("exogenous must share response dtype and device")
    u_times = times if exogenous_times is None else exogenous_times
    validate_times(u_times)
    if u_times.dtype != times.dtype or u_times.device != times.device:
        raise ValueError("exogenous times must share time dtype and device")
    if exogenous.ndim != 2 or len(exogenous) != len(u_times):
        raise ValueError("exogenous must align with exogenous times")
    if not exogenous_lags or any(not math.isfinite(v) or v < 0 for v in exogenous_lags):
        raise ValueError("exogenous lags must be finite and nonnegative")
    if len(set(exogenous_lags)) != len(exogenous_lags):
        raise ValueError("exogenous lags must be unique")
    available = u_times if exogenous_available_times is None else exogenous_available_times
    validate_times(available)
    if available.shape != u_times.shape or available.device != u_times.device:
        raise ValueError("exogenous availability must align with exogenous times")
    finite = torch.isfinite(exogenous).all(dim=-1)
    result, valid = [], []
    for x, row in zip(response, rows, strict=True):
        decision = decision_times[row]
        parts = []
        for lag in exogenous_lags:
            requested = decision - lag
            mask = finite & (available <= decision) & (u_times <= requested)
            if max_age is not None:
                mask = mask & (u_times >= requested - max_age)
            idx = mask.nonzero(as_tuple=True)[0]
            if not idx.numel():
                break
            parts.append(exogenous[idx[u_times[idx].argmax()]])
        if len(parts) == len(exogenous_lags):
            result.append(torch.cat((x, *parts)))
            valid.append(row)
    width = response.shape[-1] + len(exogenous_lags) * exogenous.shape[-1]
    X = torch.stack(result) if result else values.new_empty((0, width))
    indices = torch.stack(valid) if valid else rows.new_empty(0)
    return X, indices


def elapsed_autoregressive_rows(
    times: Tensor,
    values: Tensor,
    *,
    response_lags: Sequence[float],
    horizons: Sequence[float],
    target_tolerance: float = 0.0,
    **feature_kwargs,
) -> AutoregressiveData:
    """Attach observed targets at or after requested positive elapsed horizons.

    Match the earliest observation in [decision+h, decision+h+tolerance].
    No interpolation or nearest-past target is used. Decisions are observed
    response timestamps. Strictly increasing response times are required.
    All requested targets must exist and be finite. Split by actual target
    availability, not by nominal forecast time.
    """
    validate_times(times)
    if (times[1:] <= times[:-1]).any():
        raise ValueError("times must be strictly increasing")
    if not math.isfinite(target_tolerance) or target_tolerance < 0:
        raise ValueError("target_tolerance must be finite and nonnegative")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be unique")
    requested = forecast_times(times, horizons)
    X, rows = elapsed_autoregressive_features(
        times, values, times, response_lags=response_lags, **feature_kwargs
    )
    target_times = requested[rows]
    idx = torch.searchsorted(times, target_times.contiguous())
    safe = idx.clamp_max(len(times) - 1)
    valid = ((idx < len(times)) & (times[safe] <= target_times + target_tolerance)).all(dim=-1)
    targets = safe[valid]
    Y = values[targets].flatten(start_dim=1)
    finite = torch.isfinite(Y).all(dim=-1)
    return AutoregressiveData(X[valid][finite], Y[finite], rows[valid][finite], targets[finite])
