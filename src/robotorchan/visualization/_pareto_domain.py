"""Finite raw-space pools for conditional posterior-mean Pareto estimation."""

from itertools import product
from math import isfinite, prod

import torch
from botorch.models import MixedSingleTaskGP, ModelListGP
from torch import Tensor

from robotorchan.visualization._gp import _group_label

_MAX_POOL = 10000


def _domain(model, bounds):
    children = tuple(model.models) if isinstance(model, ModelListGP) else (model,)
    raws = [getattr(child, "raw_train_X", None) for child in children]
    raw = None
    if all(isinstance(x, Tensor) for x in raws):
        if any(
            x.ndim != 2
            or not all(x.shape)
            or not x.is_floating_point()
            or not torch.isfinite(x).all()
            for x in raws
        ):
            raise ValueError("Expected finite nonempty raw training matrices.")
        if any(
            x.shape[1] != raws[0].shape[1] or x.dtype != raws[0].dtype or x.device != raws[0].device
            for x in raws
        ):
            raise ValueError("ModelListGP raw inputs must agree on dimension, dtype and device.")
        raw = torch.cat(raws)
    if bounds is None:
        if raw is None:
            raise ValueError("Automatic Pareto bounds require raw_train_X; supply bounds.")
        bounds = torch.stack((raw.min(0).values, raw.max(0).values))
    else:
        reference = raw
        if reference is None:
            parameters = getattr(model, "parameters", None)
            reference = next(iter(parameters()), None) if callable(parameters) else None
        if reference is not None:
            bounds = torch.as_tensor(bounds, dtype=reference.dtype, device=reference.device)
        else:
            bounds = torch.as_tensor(bounds)
            if not bounds.is_floating_point():
                bounds = bounds.to(torch.get_default_dtype())
    if (
        bounds.ndim != 2
        or bounds.shape[0] != 2
        or not bounds.shape[1]
        or not bounds.is_floating_point()
        or not torch.isfinite(bounds).all()
        or (bounds[0] > bounds[1]).any()
    ):
        raise ValueError("bounds must be finite 2 by d lower and upper limits.")
    d = bounds.shape[1]
    if raw is not None and raw.shape[1] != d:
        raise ValueError("bounds and raw training inputs must have the same dimension.")
    if any(
        isinstance(child, MixedSingleTaskGP) and not hasattr(child, "cat_dims")
        for child in children
    ):
        raise ValueError("Mixed model lacks public cat_dims; provide prediction_X explicitly.")
    cat_sets = [{i % d for i in getattr(child, "cat_dims", ())} for child in children]
    if any(cats != cat_sets[0] for cats in cat_sets):
        raise ValueError("ModelListGP children must agree on categorical dimensions.")
    cats = cat_sets[0]
    if cats and raw is None:
        raise ValueError("Categorical Pareto pools require raw_train_X for observed levels.")
    levels = {}
    for i in cats:
        values = raw[:, i].unique(sorted=True)
        levels[i] = values[(values >= bounds[0, i]) & (values <= bounds[1, i])]
        if not len(levels[i]):
            raise ValueError(f"No observed categorical levels in bounds for x{i}.")
    return bounds, levels


def _condition(bounds, levels, fixed):
    for i, value in fixed.items():
        if type(i) is not int or not 0 <= i < bounds.shape[1]:
            raise ValueError("Invalid fixed feature index.")
        if not isfinite(value) or not bounds[0, i] <= value <= bounds[1, i]:
            raise ValueError(f"Fixed value for x{i} must lie within bounds.")
        if i in levels and not (levels[i] == value).any():
            raise ValueError(f"Fixed categorical value for x{i} is not observed.")


def _group_conditions(bounds, levels, fixed_features, group_by, group_values):
    fixed = dict(fixed_features or {})
    _condition(bounds, levels, fixed)
    if group_by is None:
        if group_values is not None:
            raise ValueError("group_values requires group_by.")
        return [(None, fixed)]
    dims = (group_by,) if type(group_by) is int else tuple(group_by)
    if (
        not dims
        or len(set(dims)) != len(dims)
        or any(type(i) is not int or not 0 <= i < bounds.shape[1] for i in dims)
        or set(dims).intersection(fixed)
    ):
        raise ValueError("Invalid group dimensions or conflict with fixed_features.")
    if group_values is None:
        if any(i not in levels for i in dims):
            raise ValueError("Specify group_values for noncategorical group dimensions.")
        if prod(len(levels[i]) for i in dims) > 50:
            raise ValueError("Specify 1 to 50 distinct groups.")
        groups = list(product(*(levels[i].tolist() for i in dims)))
    else:
        groups = [
            (v,) if len(dims) == 1 and not isinstance(v, (tuple, list)) else tuple(v)
            for v in group_values
        ]
    if (
        not groups
        or len(groups) > 50
        or any(len(v) != len(dims) for v in groups)
        or len(set(groups)) != len(groups)
    ):
        raise ValueError("Specify 1 to 50 distinct groups matching group dimensions.")
    conditions = []
    for values in groups:
        condition = {**fixed, **dict(zip(dims, values, strict=True))}
        _condition(bounds, levels, condition)
        conditions.append((_group_label(dims, values), condition))
    return conditions


def _pool(bounds, levels, fixed, sampling, resolution, num_samples, seed):
    free = [i for i in range(bounds.shape[1]) if i not in fixed]
    continuous = [i for i in free if i not in levels and bounds[0, i] < bounds[1, i]]
    categorical = [i for i in free if i in levels]
    strata = prod(len(levels[i]) for i in categorical)
    grid_size = strata * resolution ** len(continuous)
    if sampling == "auto":
        sampling = "grid" if len(continuous) <= 2 and grid_size <= _MAX_POOL else "sobol"
    if sampling == "grid":
        if grid_size > _MAX_POOL:
            raise ValueError(
                "Grid exceeds 10000 points per group; choose Sobol or lower resolution."
            )
        axes = [
            bounds.new_tensor([fixed[i]])
            if i in fixed
            else levels[i]
            if i in levels
            else torch.linspace(
                bounds[0, i],
                bounds[1, i],
                resolution if i in continuous else 1,
                dtype=bounds.dtype,
                device=bounds.device,
            )
            for i in range(bounds.shape[1])
        ]
        return torch.cartesian_prod(*axes).reshape(-1, bounds.shape[1])
    if strata > num_samples:
        raise ValueError("num_samples must cover all categorical combinations.")
    # A common scrambled Sobol sequence in each stratum makes conditional comparisons repeatable.
    per_stratum = num_samples // strata if continuous else 1
    remainder = num_samples % strata if continuous else 0
    unit = (
        torch.quasirandom.SobolEngine(len(continuous), scramble=True, seed=seed)
        .draw(per_stratum + int(remainder > 0), dtype=bounds.dtype)
        .to(bounds.device)
        if continuous
        else bounds.new_empty((1, 0))
    )
    parts = []
    for index, combination in enumerate(product(*(levels[i].tolist() for i in categorical))):
        n = per_stratum + int(index < remainder)
        X = bounds[0].expand(n, -1).clone()
        if continuous:
            X[:, continuous] = bounds[0, continuous] + unit[:n] * (
                bounds[1, continuous] - bounds[0, continuous]
            )
        for i, value in zip(categorical, combination, strict=True):
            X[:, i] = value
        for i, value in fixed.items():
            X[:, i] = value
        parts.append(X)
    return torch.cat(parts)


def _conditional_pools(
    model,
    *,
    bounds,
    fixed_features,
    group_by,
    group_values,
    sampling,
    resolution,
    num_samples,
    seed,
):
    if model is None:
        raise ValueError("Automatic prediction pools require a model.")
    if sampling not in ("auto", "grid", "sobol"):
        raise ValueError("sampling must be auto, grid or sobol.")
    if type(resolution) is not int or not 2 <= resolution <= _MAX_POOL:
        raise ValueError("resolution must be between 2 and 10000.")
    if type(num_samples) is not int or not 1 <= num_samples <= _MAX_POOL:
        raise ValueError("num_samples must be between 1 and 10000.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    bounds, levels = _domain(model, bounds)
    for label, fixed in _group_conditions(bounds, levels, fixed_features, group_by, group_values):
        yield label, _pool(bounds, levels, fixed, sampling, resolution, num_samples, seed)
