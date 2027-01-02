"""Shared Study argument resolution for automatic slices and surfaces."""

from dataclasses import replace


def study_axes(study, source, X, data, options):
    """Resolve public parameter names before accessing a lazily fitted model."""
    from robotorchan.study.study import Study

    if not isinstance(study, Study):
        raise TypeError("study must be a Study.")
    if source is not None or X is not None or data is not None:
        raise ValueError("study cannot be combined with a model, acquisition, X or data.")
    if any(k in options for k in ("train_X", "train_Y", "direction")):
        raise ValueError("study supplies training data and direction.")
    names = tuple(study.search_space.bounds)

    def index(key):
        if isinstance(key, str) and key in names:
            return names.index(key)
        if type(key) is int and 0 <= key < len(names):
            return key
        raise ValueError(f"Unknown Study dimension {key!r}, expected one of {names}.")

    return names, index


def map_axes(values, index):
    if values is None:
        return None
    mapped = {index(key): value for key, value in values.items()}
    if len(mapped) != len(values):
        raise ValueError("Duplicate Study dimension.")
    return mapped


def resolve_slice(study, source, X, data, group_by, options):
    names, index = study_axes(study, source, X, data, options)
    dim = index(options.get("dimension", 0))
    options["dimension"] = dim
    options.setdefault("x_range", study.search_space.bounds[names[dim]])
    groups = ()
    if group_by is not None:
        keys = group_by if isinstance(group_by, (tuple, list)) else (group_by,)
        groups = tuple(index(key) for key in keys)
        if not groups or dim in groups or len(set(groups)) != len(groups):
            raise ValueError("Invalid Study group dimensions.")
    fixed = {}
    for key, value in (options.get("fixed_features") or {}).items():
        i = index(key)
        if i == dim or i in groups or i in fixed:
            raise ValueError(f"Conflicting fixed feature {key!r}.")
        fixed[i] = value
    options["fixed_features"] = fixed
    return names, groups or None


def objective_scale(data, study, names, dim):
    """Undo maximization encoding for posterior values and reverse interval endpoints."""
    if study is None:
        return data

    def negate(values):
        return None if values is None else tuple(-v for v in values)

    series = data.series
    if study.direction == "minimize":
        series = tuple(
            replace(s, y=negate(s.y), lower=negate(s.upper), upper=negate(s.lower)) for s in series
        )
    return replace(data, series=series, xlabel=names[dim])
