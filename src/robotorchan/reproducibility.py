"""Data-only configuration and Study history persistence.

A replay restores observations, not fitted models or RNG state. Reference
identifiers are external dependencies; the caller supplies trusted objects.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from robotorchan.configuration import ConfigurationError, build_component, validate_config
from robotorchan.study.trial import Trial, TrialState

__all__ = [
    "configuration_digest",
    "environment_provenance",
    "load_configuration",
    "load_study_history",
    "reference_names",
    "restore_study",
    "save_configuration",
    "save_study_history",
    "trial_from_record",
    "trial_to_record",
]

_VERSION = 1
_PACKAGES = (
    "robotorchan",
    "torch",
    "botorch",
    "gpytorch",
    "linear_operator",
    "numpy",
    "scipy",
    "pyro-ppl",
    "arviz-stats",
    "sbi",
)
_TRIAL_FIELDS = {
    "number",
    "params",
    "state",
    "value",
    "evaluation_mask",
    "observations",
    "actual_costs",
    "decision_time",
    "evaluation_time",
    "available_time",
    "output_available_times",
}

_BATCH_FIELDS = {"batch_id", "batch_index", "batch_size"}


def _reject_constant(value: str) -> Any:
    raise ConfigurationError(f"Invalid JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigurationError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read(path: str | Path) -> Any:
    try:
        return json.loads(
            Path(path).read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except (ValueError, RecursionError) as error:
        raise ConfigurationError(f"Invalid JSON: {error}") from error


def _write(path: str | Path, payload: Any) -> None:
    # Serialize and validate before touching the target file.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")


def save_configuration(path: str | Path, config: Any) -> None:
    """Save a validated descriptor, without serializing runtime objects."""
    _write(path, validate_config(config))


def load_configuration(path: str | Path) -> dict[str, Any]:
    """Load a validated descriptor without constructing components."""
    return validate_config(_read(path))


def configuration_digest(config: Any) -> str:
    """Hash the validated JSON descriptor, preserving ordered domain mappings.

    Dictionary order is significant for named Study dimensions. This digest
    identifies the serialized descriptor, not semantic equivalence of models.
    """
    payload = json.dumps(validate_config(config), separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def reference_names(config: Any) -> tuple[str, ...]:
    """List required external reference identifiers without resolving them."""
    names: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if set(value) == {"$ref"} and isinstance(value["$ref"], str):
                names.add(value["$ref"])
            else:
                for item in value.values():
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(validate_config(config))
    return tuple(sorted(names))


def environment_provenance() -> dict[str, Any]:
    """Record versions without importing scientific packages or mutating RNGs."""
    packages = {}
    for name in _PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": packages,
    }


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _numeric_map(value: Any) -> bool:
    return type(value) is dict and all(
        type(key) is str and bool(key) and _number(item) for key, item in value.items()
    )


def trial_to_record(trial: Trial) -> dict[str, Any]:
    """Encode a native Trial snapshot without pickle or private state."""
    if not isinstance(trial, Trial):
        raise TypeError("Expected a Trial snapshot")
    record = {
        "number": trial.number,
        "params": dict(trial.params),
        "state": trial.state.value,
        "value": trial.value,
        "evaluation_mask": list(trial.evaluation_mask),
        "observations": dict(trial.observations),
        "actual_costs": dict(trial.actual_costs),
        "decision_time": trial.decision_time,
        "evaluation_time": trial.evaluation_time,
        "available_time": trial.available_time,
        "output_available_times": dict(trial.output_available_times),
    }
    if trial.batch_id is not None:
        record.update(
            batch_id=trial.batch_id, batch_index=trial.batch_index, batch_size=trial.batch_size
        )
    if trial.generation:
        record["generation"] = dict(trial.generation)
    trial_from_record(record)
    return record


def trial_from_record(record: Any) -> Trial:
    """Validate fields and delegate lifecycle invariants to native Trial."""
    if type(record) is not dict or set(record) not in (
        _TRIAL_FIELDS,
        _TRIAL_FIELDS | _BATCH_FIELDS,
        _TRIAL_FIELDS | {"generation"},
        _TRIAL_FIELDS | _BATCH_FIELDS | {"generation"},
    ):
        raise ConfigurationError("Invalid trial record fields")
    if type(record["number"]) is not int or record["number"] < 0:
        raise ConfigurationError("Invalid trial number")
    for name in ("params", "observations", "actual_costs", "output_available_times"):
        if not _numeric_map(record[name]):
            raise ConfigurationError(f"Invalid trial {name}")
    for name in ("value", "decision_time", "evaluation_time", "available_time"):
        if record[name] is not None and not _number(record[name]):
            raise ConfigurationError(f"Invalid trial {name}")
    mask = record["evaluation_mask"]
    if type(mask) is not list or any(type(name) is not str or not name for name in mask):
        raise ConfigurationError("Invalid evaluation mask")
    try:
        state = TrialState(record["state"])
        return Trial(**{**record, "state": state, "evaluation_mask": tuple(mask)})
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"Invalid trial snapshot: {error}") from error


def _scalar_history(records: Any) -> tuple[Trial, ...]:
    if type(records) is not list:
        raise ConfigurationError("Expected trial record array")
    trials = tuple(trial_from_record(record) for record in records)
    numbers = [trial.number for trial in trials]
    if numbers != sorted(set(numbers)):
        raise ConfigurationError("Trial numbers must be strictly increasing")
    if any(trial.evaluation_mask or trial.decision_time is not None for trial in trials):
        raise ConfigurationError("Portable Study replay supports untimed scalar trials only")
    return trials


def _study_descriptor(config: Any) -> dict[str, Any]:
    validated = validate_config(config)
    if validated["kind"] != "study":
        raise ConfigurationError("Expected a Study descriptor")
    return validated


def save_study_history(
    path: str | Path,
    config: Any,
    study: Any,
    *,
    reference_versions: Mapping[str, str] | None = None,
) -> None:
    """Save the caller's Study descriptor and snapshots, not a model checkpoint.

    The supplied descriptor must describe the Study. External object versions
    are optional user-supplied identifiers, not automatically verified hashes.
    """
    from robotorchan.study.study import Study

    config = _study_descriptor(config)
    if not isinstance(study, Study):
        raise TypeError("Expected a native Study")
    records = [trial_to_record(trial) for trial in study.trials]
    _scalar_history(records)
    names = reference_names(config)
    versions = dict(reference_versions or {})
    _validate_reference_versions(versions, names)
    _write(
        path,
        {
            "schema_version": _VERSION,
            "replay_mode": "observations_only",
            "config": config,
            "config_sha256": configuration_digest(config),
            "required_references": list(names),
            "reference_versions": versions,
            "environment": environment_provenance(),
            "trials": records,
        },
    )


def _validate_reference_versions(value: Any, names: tuple[str, ...]) -> None:
    if type(value) is not dict or any(
        key not in names or type(item) is not str or not item.strip() for key, item in value.items()
    ):
        raise ConfigurationError("Invalid reference versions")


def load_study_history(path: str | Path) -> dict[str, Any]:
    """Validate a history artifact without constructing a Study or fitting."""
    record = _read(path)
    keys = {
        "schema_version",
        "replay_mode",
        "config",
        "config_sha256",
        "required_references",
        "reference_versions",
        "environment",
        "trials",
    }
    if type(record) is not dict or set(record) != keys:
        raise ConfigurationError("Invalid Study history fields")
    if type(record["schema_version"]) is not int or record["schema_version"] != _VERSION:
        raise ConfigurationError("Unsupported Study history version")
    if record["replay_mode"] != "observations_only":
        raise ConfigurationError("Unsupported replay mode")
    config = _study_descriptor(record["config"])
    if configuration_digest(config) != record["config_sha256"]:
        raise ConfigurationError("Configuration checksum mismatch")
    names = reference_names(config)
    if record["required_references"] != list(names):
        raise ConfigurationError("Reference manifest mismatch")
    _validate_reference_versions(record["reference_versions"], names)
    environment = record["environment"]
    if type(environment) is not dict or set(environment) != {
        "python",
        "system",
        "machine",
        "packages",
    }:
        raise ConfigurationError("Invalid environment provenance")
    if any(type(environment[key]) is not str for key in ("python", "system", "machine")):
        raise ConfigurationError("Invalid environment provenance")
    packages = environment["packages"]
    if (
        type(packages) is not dict
        or set(packages) != set(_PACKAGES)
        or any(item is not None and type(item) is not str for item in packages.values())
    ):
        raise ConfigurationError("Invalid package provenance")
    _scalar_history(record["trials"])
    return record


def restore_study(
    path: str | Path,
    *,
    references: Mapping[str, Any] | None = None,
    reference_versions: Mapping[str, str] | None = None,
) -> Any:
    """Restore native Study observations, with fresh model fitting on future asks.

    The configured seed is reused, but RNG progress is not restored; subsequent
    candidate sequences need not match an uninterrupted run.
    """
    record = load_study_history(path)
    refs = {} if references is None else references
    missing = set(record["required_references"]) - refs.keys()
    if missing:
        raise ConfigurationError(f"Missing runtime references: {sorted(missing)}")
    versions = dict(reference_versions or {})
    for key, expected in record["reference_versions"].items():
        if versions.get(key) != expected:
            raise ConfigurationError(f"Reference version mismatch: {key}")
    return build_component(
        record["config"],
        references=refs,
        initial_trials=_scalar_history(record["trials"]),
    )
