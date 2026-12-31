"""Discover factory components and configured scientific procedures without executing them.

Signature metadata is descriptive, not a validation schema. In particular,
a Python annotation or default does not establish portable configuration support.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any, Literal

ComponentKind = Literal[
    "model",
    "acquisition",
    "optimizer",
    "search_strategy",
    "model_proposal",
    "analysis",
    "inverse_forward",
    "inverse_problem",
    "inverse_posterior",
]
_SCIENTIFIC_KINDS = ("analysis", "inverse_forward", "inverse_problem", "inverse_posterior")
_ANALYSIS_EXTRAS = {
    "sample_inverse_pyro": ("inverse-sampling", "pyro-ppl"),
    "inverse_chain_diagnostics": ("inverse-sampling", "arviz-stats"),
    "fit_inverse_sbi": ("inverse-sbi", "sbi"),
}
__all__ = [
    "ComponentKind",
    "configuration_coverage",
    "configuration_parameter_audit",
    "describe_component",
    "list_components",
]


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
    """List factory names or explicitly configurable scientific entry points."""
    if kind in _SCIENTIFIC_KINDS:
        from robotorchan.configuration import list_configurable_components

        return list_configurable_components(kind)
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
    For deferred analyses, resolution identifies the callable. Optional
    packages in metadata are required only when the analysis runs.
    """
    from robotorchan.configuration import _scientific_constructor, list_configurable_components

    supported = list_configurable_components(kind)
    try:
        if name not in list_components(kind):
            raise KeyError(f"Unknown {kind} {name!r}")
        if kind in _SCIENTIFIC_KINDS:
            canonical, aliases = name, ()
            constructor = _scientific_constructor(kind, name)
            route = "analysis" if kind == "analysis" else "class"
            metadata = {"deferred": kind == "analysis", "module": constructor.__module__}
            if name in _ANALYSIS_EXTRAS:
                extra, package = _ANALYSIS_EXTRAS[name]
                metadata.update(optional_extra=extra, runtime_package=package)
        elif kind == "model":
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
    if canonical in ("FunctionalInputGP", "FunctionalOutputGP", "FunctionToFunctionGP"):
        curves = canonical != "FunctionalInputGP"
        metadata = {
            **_data(metadata),
            "capabilities": {
                "functional_input": canonical != "FunctionalOutputGP",
                "functional_output": curves,
                "response_shape": "coordinate rows or [...,q,m]" if curves else "[...,q,1]",
                "partial_observations": "coordinate mode" if curves else False,
                "joint_samples": True,
                "fantasy": "verify native posterior",
                "data_fidelity": canonical == "FunctionalOutputGP",
            },
        }
    elif canonical in ("CurveImprovement", "CurveKnowledgeGradient", "qFunctionalVariance"):
        metadata = {
            **(_data(metadata) or {}),
            "capabilities": {
                "purpose": "active_learning"
                if canonical == "qFunctionalVariance"
                else "bayesian_optimization",
                "posterior": {
                    "CurveImprovement": "decoded joint draws",
                    "CurveKnowledgeGradient": "coordinate Gaussian",
                    "qFunctionalVariance": "joint Gaussian",
                }[canonical],
                "partial_measurements": canonical != "CurveImprovement",
                "q_batch": canonical != "CurveKnowledgeGradient",
            },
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
    elif kind == "model" and name in ("SklearnBinaryClassifier", "SklearnMulticlassClassifier"):
        configuration_status = "base_class_only"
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
    excluded = []
    for name in sorted(names - supported):
        metadata = describe_component(kind, name)
        if metadata["configuration_status"] == "alias_only":
            aliases.append(name)
        elif metadata["configuration_status"] == "base_class_only":
            excluded.append(name)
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
        "base_class_only": excluded,
        "import_unavailable": unavailable,
        "configuration_only": sorted(supported - names),
    }


def configuration_parameter_audit(kind: ComponentKind, name: str, /) -> dict[str, Any]:
    """Compare a direct configuration contract with its public Python signature.

    Variadic keywords can accept additional parameters but do not prove their
    semantics. Required runtime inputs of deferred optimizers and proposals
    may intentionally remain unbound. This is static evidence, not execution.
    """
    from robotorchan.configuration import configuration_schema, list_configurable_components

    metadata = describe_component(kind, name)
    result = {
        "kind": kind,
        "name": name,
        "route": metadata["route"],
        "configuration_status": metadata["configuration_status"],
        "signature_status": metadata["signature_status"],
        "matched": [],
        "native_only": [],
        "native_required_only": [],
        "config_only": [],
        "positional_array_adapters": [],
        "variadic_keyword_candidates": [],
        "required_at_runtime": [],
        "config_required_native_optional": [],
    }
    if name not in list_configurable_components(kind):
        return result
    if metadata["signature_status"] != "available":
        return result
    schema = configuration_schema(kind, name)["properties"]["params"]
    configured = set(schema["properties"])
    required = set(schema["required"])
    parameters = metadata["parameters"]
    native = {
        row["name"]: row
        for row in parameters
        if row["kind"] in ("positional_or_keyword", "keyword_only")
    }
    native_required = {name for name, row in native.items() if row["required"]}
    variadic = any(row["kind"] == "var_keyword" for row in parameters)
    extra = configured - native.keys()
    positional_arrays = {
        "ClassificationModelList": "models",
        "HeterogeneousModel": "models",
        "ModelListGP": "models",
        "GPBinaryClassificationEnsemble": "members",
        "HeterogeneousBinaryClassificationEnsemble": "members",
        "MulticlassClassificationEnsemble": "members",
        "OrdinalClassificationEnsemble": "members",
    }
    if kind == "model" and any(row["kind"] == "var_positional" for row in parameters):
        adapter = positional_arrays.get(name)
        if adapter in extra and adapter in required:
            result["positional_array_adapters"] = [adapter]
            extra.remove(adapter)
    missing_required = native_required - configured
    result["matched"] = sorted(configured & native.keys())
    result["native_only"] = sorted(native.keys() - configured)
    if kind in ("optimizer", "model_proposal"):
        result["required_at_runtime"] = sorted(missing_required)
    else:
        result["native_required_only"] = sorted(missing_required)
    result["config_required_native_optional"] = sorted(required & (native.keys() - native_required))
    result["variadic_keyword_candidates" if variadic else "config_only"] = sorted(extra)
    return result
