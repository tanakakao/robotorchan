"""Discover existing factory components without constructing or fitting them.

Signature metadata is descriptive, not a validation schema. In particular,
a Python annotation or default does not establish portable configuration support.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any, Literal

ComponentKind = Literal["model", "acquisition", "optimizer", "search_strategy", "model_proposal"]
__all__ = ["ComponentKind", "configuration_coverage", "describe_component", "list_components"]


def _data(value: Any) -> Any:
    """Convert trusted registry metadata, not arbitrary runtime objects."""
    if isinstance(value, Enum):
        return _data(value.value)
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _data(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, (tuple, list)):
        return [_data(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_data(item) for item in value)
    raise TypeError("Not data-only metadata")


def _parameters(constructor: Any) -> tuple[str, list[dict[str, Any]]]:
    try:
        signature = inspect.signature(constructor)
    except (TypeError, ValueError):
        return "unavailable", []
    parameters = []
    for parameter in signature.parameters.values():
        default = parameter.default
        variadic = parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )
        row = {
            "name": parameter.name,
            "kind": parameter.kind.name.lower(),
            "required": default is inspect.Parameter.empty and not variadic,
            "annotation": (
                None
                if parameter.annotation is inspect.Parameter.empty
                else inspect.formatannotation(parameter.annotation)
            ),
            "default_status": "absent",
        }
        if default is not inspect.Parameter.empty:
            try:
                # Only literal defaults are exposed as values; do not turn a
                # tensor, callable or dataclass instance into a portable default.
                if type(default) not in (str, bool, int, float, tuple, list, type(None)):
                    raise TypeError("Opaque default")
                row["default"] = _literal(default)
                row["default_status"] = "literal"
            except TypeError:
                row["default_status"] = "opaque"
        parameters.append(row)
    return "available", parameters


def _literal(value: Any) -> Any:
    if type(value) in (tuple, list):
        return [_literal(item) for item in value]
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise TypeError("Opaque default")


def list_components(kind: ComponentKind) -> tuple[str, ...]:
    """List existing accepted names, including legacy builder and classification IDs."""
    if kind == "model":
        from robotorchan.models.factory import list_model_builders, list_models

        return tuple(sorted(set(list_models(include_builders=True)) | set(list_model_builders())))
    if kind == "acquisition":
        from robotorchan.acquisition.factory import list_acquisition_builders, list_acquisitions

        return tuple(
            sorted(
                set(list_acquisitions(include_builders=True))
                | set(list_acquisition_builders())
                | {"FunctionalVarianceReduction"}
            )
        )
    if kind == "optimizer":
        from robotorchan.optim.factory import list_optimizers

        return list_optimizers()
    if kind == "search_strategy":
        from robotorchan.optim.search_factory import list_search_strategies

        return list_search_strategies()
    if kind == "model_proposal":
        from robotorchan.optim.factory import list_model_proposals

        return list_model_proposals()
    raise ValueError(f"Unknown component kind {kind!r}")


def _model(name: str) -> tuple[str, tuple[str, ...], Any, Any, str]:
    from robotorchan.models.classification.registry import CLASSIFICATION_MODEL_REGISTRY
    from robotorchan.models.factory import (
        get_model_builder_registry_entry,
        get_model_constructor,
        list_model_builders,
    )
    from robotorchan.models.registry import MODEL_REGISTRY

    if name in list_model_builders() or name in list_model_builders(canonical=True):
        entry = get_model_builder_registry_entry(name)
        return entry.public_name, (entry.name,), get_model_constructor(name), entry, "builder"
    constructor = get_model_constructor(name)
    canonical = constructor.__name__
    classification = [
        entry
        for entry in CLASSIFICATION_MODEL_REGISTRY.values()
        if entry.model_class is constructor
    ]
    aliases = tuple(
        sorted(entry.model_id for entry in classification if entry.model_id != canonical)
    )
    if classification:
        # Preserve the selected registry ID's metadata rather than guessing
        # that distinct IDs with the same constructor have identical semantics.
        entry = CLASSIFICATION_MODEL_REGISTRY.get(name, classification[0])
        metadata = {
            "model_id": entry.model_id,
            "family": entry.family,
            "num_classes": entry.num_classes,
            "capabilities": _data(entry.capabilities),
        }
        return canonical, aliases, constructor, metadata, "class"
    return canonical, (), constructor, MODEL_REGISTRY.get(name), "class"


def _acquisition(name: str) -> tuple[str, tuple[str, ...], Any, Any, str]:
    from robotorchan.acquisition.factory import (
        get_acquisition_builder_registry_entry,
        get_acquisition_constructor,
        list_acquisition_builders,
    )
    from robotorchan.acquisition.registry import ACQUISITION_REGISTRY

    if name in list_acquisition_builders() or name in list_acquisition_builders(canonical=True):
        entry = get_acquisition_builder_registry_entry(name)
        return entry.public_name, (entry.name,), get_acquisition_constructor(name), entry, "builder"
    if name == "FunctionalVarianceReduction":
        from robotorchan.uq.active_learning import FunctionalVarianceReduction

        return name, (), FunctionalVarianceReduction, None, "class"
    return name, (), get_acquisition_constructor(name), ACQUISITION_REGISTRY.get(name), "class"


def _optimization(kind: ComponentKind, name: str) -> tuple[str, tuple[str, ...], Any, Any, str]:
    from robotorchan.optim.capabilities import OPTIMIZER_CAPABILITIES
    from robotorchan.optim.factory import (
        create_model_proposal,
        create_optimizer,
        get_model_proposal_registry_entry,
        get_temporal_optimizer_registry_entry,
        list_temporal_optimizers,
    )
    from robotorchan.optim.search_factory import resolve_search_strategy

    if kind == "search_strategy":
        return name, (), resolve_search_strategy(name), None, "class"
    if kind == "model_proposal":
        entry = get_model_proposal_registry_entry(name)
        return name, (), create_model_proposal(name).func, entry, "proposal"
    if name in OPTIMIZER_CAPABILITIES:
        return name, (), create_optimizer(name), OPTIMIZER_CAPABILITIES[name], "dispatcher"
    entry = (
        get_temporal_optimizer_registry_entry(name) if name in list_temporal_optimizers() else None
    )
    return name, (), create_optimizer(name), entry, "dedicated"


def describe_component(kind: ComponentKind, name: str, /) -> dict[str, Any]:
    """Return JSON-compatible discovery metadata for one registered name.

    No model construction, fitting or optimization is performed. Optional
    dependency failures are reported separately from configuration support.
    """
    from robotorchan.configuration import list_configurable_components

    supported = list_configurable_components(kind)
    try:
        if name not in list_components(kind):
            raise KeyError(f"Unknown {kind} {name!r}")
        if kind == "model":
            canonical, aliases, constructor, metadata, route = _model(name)
        elif kind == "acquisition":
            canonical, aliases, constructor, metadata, route = _acquisition(name)
        else:
            canonical, aliases, constructor, metadata, route = _optimization(kind, name)
    except ImportError as error:
        return {
            "kind": kind,
            "name": name,
            "canonical_name": None,
            "aliases": [],
            "route": "unresolved",
            "resolution_status": "import_unavailable",
            "missing_dependency": error.name,
            "signature_status": "unavailable",
            "parameters": [],
            "metadata": None,
            "configuration_status": "supported" if name in supported else "unverified",
        }
    status, parameters = _parameters(constructor)
    if route == "dispatcher":
        # The selected backend is already bound by the factory; it is not
        # another independent configuration parameter.
        parameters = [row for row in parameters if row["name"] != "optimizer"]
    configuration_status = "unverified"
    if name in supported:
        configuration_status = "supported"
    elif canonical in supported:
        configuration_status = "alias_only"
    return {
        "kind": kind,
        "name": name,
        "canonical_name": canonical,
        "aliases": list(aliases),
        "route": route,
        "resolution_status": "resolved",
        "signature_status": status,
        "parameters": parameters,
        "metadata": metadata if isinstance(metadata, dict) else _data(metadata),
        "configuration_status": configuration_status,
    }


def configuration_coverage(kind: ComponentKind, /) -> dict[str, Any]:
    """Count accepted factory identifiers, distinguishing aliases from direct contracts."""
    from robotorchan.configuration import list_configurable_components

    names = set(list_components(kind))
    supported = set(list_configurable_components(kind))
    direct = sorted(names & supported)
    aliases = []
    unverified = []
    unavailable = []
    for name in sorted(names - supported):
        metadata = describe_component(kind, name)
        if metadata["configuration_status"] == "alias_only":
            aliases.append(name)
        elif metadata["resolution_status"] == "import_unavailable":
            unavailable.append(name)
        else:
            unverified.append(name)
    return {
        "kind": kind,
        "total_identifiers": len(names),
        "direct_count": len(direct),
        "direct_fraction": len(direct) / len(names) if names else None,
        "direct": direct,
        "alias_only": aliases,
        "unverified": unverified,
        "import_unavailable": unavailable,
        "configuration_only": sorted(supported - names),
    }
