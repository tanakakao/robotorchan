"""Versioned data-only configuration with explicit component contracts.

Discovery is broader than configuration support. Only explicitly supported
contracts can construct components; runtime references are supplied by trusted
Python callers, never imported or evaluated from configuration text.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ConfigurationError",
    "build_component",
    "configuration_schema",
    "list_configurable_components",
    "validate_config",
]


class ConfigurationError(ValueError):
    """Invalid or unsupported portable configuration."""


@dataclass(frozen=True)
class _Parameter:
    kind: str
    required: bool = False
    runtime_type: str | None = None
    component_kind: str | None = None


# These are portable parameter contracts, not copies of constructor registries.
# Extend only after verifying native semantics and execution parity.
_CONTRACTS = {
    ("model", "SingleTaskGP"): {
        "train_X": _Parameter("reference", True, "tensor"),
        "train_Y": _Parameter("reference", True, "tensor"),
        "train_Yvar": _Parameter("reference", runtime_type="tensor"),
    },
    ("acquisition", "LogExpectedImprovement"): {
        "model": _Parameter("component", True, "model", "model"),
        "best_f": _Parameter("number", True),
        "maximize": _Parameter("boolean"),
    },
}
_MAX_DEPTH = 32


def _fail(path: str, message: str) -> None:
    raise ConfigurationError(f"{path}: {message}")


def _object(value: Any, path: str) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        _fail(path, "expected an object with string keys")
    return value


def _exact_keys(
    value: dict[str, Any], required: set[str], allowed: set[str], path: str
) -> None:
    unknown = value.keys() - allowed
    if unknown:
        _fail(path, f"unknown fields: {sorted(unknown)}")
    missing = required - value.keys()
    if missing:
        _fail(path, f"missing fields: {sorted(missing)}")


def _contract(kind: Any, name: Any, path: str) -> dict[str, _Parameter]:
    if type(kind) is not str or type(name) is not str:
        _fail(path, "kind and type must be strings")
    contract = _CONTRACTS.get((kind, name))
    if contract is None:
        _fail(path, f"unsupported configuration component {kind!r}/{name!r}")
    return contract


def list_configurable_components(kind: str) -> tuple[str, ...]:
    """List explicitly supported configuration IDs, not every discovered name."""
    return tuple(sorted(name for category, name in _CONTRACTS if category == kind))


def _reference(value: Any, path: str) -> str:
    obj = _object(value, path)
    _exact_keys(obj, {"$ref"}, {"$ref"}, path)
    name = obj["$ref"]
    if type(name) is not str or not name.strip():
        _fail(path, "reference must be a nonempty string")
    return name


def _validate(value: Any, path: str, depth: int, expected_kind: str | None = None) -> None:
    if depth > _MAX_DEPTH:
        _fail(path, "configuration nesting limit exceeded")
    obj = _object(value, path)
    keys = {"version", "kind", "type", "params"}
    _exact_keys(obj, keys, keys, path)
    if type(obj["version"]) is not int or obj["version"] != 1:
        _fail(path, "unsupported configuration version")
    kind, name = obj["kind"], obj["type"]
    contract = _contract(kind, name, path)
    if expected_kind is not None and kind != expected_kind:
        _fail(path, f"expected component kind {expected_kind!r}")
    params = _object(obj["params"], f"{path}.params")
    required = {key for key, spec in contract.items() if spec.required}
    _exact_keys(params, required, set(contract), f"{path}.params")
    for key, param in params.items():
        spec = contract[key]
        location = f"{path}.params.{key}"
        if spec.kind == "reference":
            _reference(param, location)
        elif spec.kind == "component":
            if type(param) is dict and "$ref" in param:
                _reference(param, location)
            else:
                _validate(param, location, depth + 1, spec.component_kind)
        elif spec.kind == "boolean":
            if type(param) is not bool:
                _fail(location, "expected a boolean")
        elif spec.kind == "number" and (
            type(param) not in (int, float)
            or (type(param) is float and not math.isfinite(param))
        ):
            _fail(location, "expected a finite number")


def validate_config(config: Any) -> dict[str, Any]:
    """Validate structure and supported parameter types; return a detached copy.

    Runtime references and tensor shapes are checked during construction.
    No scientific computation or component construction is performed here.
    """
    _validate(config, "$", 0)
    return json.loads(json.dumps(config, allow_nan=False))


def _reference_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"$ref": {"type": "string", "pattern": r"\S"}},
        "required": ["$ref"],
        "additionalProperties": False,
    }


def _schema(kind: str, name: str, active: frozenset[tuple[str, str]]) -> dict[str, Any]:
    contract = _contract(kind, name, "$")
    properties = {}
    for key, spec in contract.items():
        if spec.kind == "reference":
            properties[key] = _reference_schema()
        elif spec.kind == "component":
            choices = [_reference_schema()]
            for nested_name in list_configurable_components(spec.component_kind):
                pair = (spec.component_kind, nested_name)
                if pair not in active:
                    choices.append(_schema(*pair, active | {pair}))
            properties[key] = {"oneOf": choices}
        else:
            properties[key] = {"type": spec.kind}
    return {
        "type": "object",
        "properties": {
            "version": {"type": "integer", "const": 1},
            "kind": {"const": kind},
            "type": {"const": name},
            "params": {
                "type": "object",
                "properties": properties,
                "required": sorted(key for key, spec in contract.items() if spec.required),
                "additionalProperties": False,
            },
        },
        "required": ["version", "kind", "type", "params"],
        "additionalProperties": False,
    }


def configuration_schema(kind: str, name: str, /) -> dict[str, Any]:
    """Return the JSON Schema for an explicitly supported component.

    JSON Schema describes the wire format; runtime validation also enforces
    Python type distinctions, finite numbers and reference availability.
    """
    _contract(kind, name, "$")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **_schema(kind, name, frozenset({(kind, name)})),
    }


def _resolve_reference(
    value: Any, spec: _Parameter, references: Mapping[str, Any], path: str
) -> Any:
    name = _reference(value, path)
    if name not in references:
        _fail(path, f"missing runtime reference {name!r}")
    result = references[name]
    if spec.runtime_type == "tensor":
        from torch import Tensor

        if not isinstance(result, Tensor):
            _fail(path, "runtime reference must be a Tensor")
    elif spec.runtime_type == "model":
        from botorch.models.model import Model

        if not isinstance(result, Model):
            _fail(path, "runtime reference must be a BoTorch Model")
    return result


def _build(config: dict[str, Any], references: Mapping[str, Any], path: str) -> Any:
    kind, name = config["kind"], config["type"]
    contract = _contract(kind, name, path)
    params = {}
    for key, value in config["params"].items():
        spec = contract[key]
        location = f"{path}.params.{key}"
        if spec.kind == "reference" or (spec.kind == "component" and "$ref" in value):
            params[key] = _resolve_reference(value, spec, references, location)
        elif spec.kind == "component":
            params[key] = _build(value, references, location)
        else:
            params[key] = value
    # Resolve only fixed categories and names validated against explicit
    # contracts. Never import a module path supplied by the configuration.
    if kind == "model":
        from robotorchan.models.factory import get_model_constructor

        constructor = get_model_constructor(name)
    elif kind == "acquisition":
        from robotorchan.acquisition.factory import get_acquisition_constructor

        constructor = get_acquisition_constructor(name)
    else:
        _fail(path, f"no construction route for {kind!r}")
    return constructor(**params)


def build_component(
    config: Any, *, references: Mapping[str, Any] | None = None
) -> Any:
    """Build the original native component using trusted runtime objects.

    Does not implicitly fit models or run optimization. Native constructor
    errors remain visible (e.g. invalid tensor shapes or incompatible models).
    """
    validated = validate_config(config)
    return _build(validated, {} if references is None else references, "$")
