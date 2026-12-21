"""Portable configuration validation and native construction contracts."""

import json

import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement

from robotorchan.configuration import (
    ConfigurationError,
    build_component,
    configuration_schema,
    list_configurable_components,
    validate_config,
)
from robotorchan.models import SingleTaskGP


def _model_config():
    return {
        "version": 1,
        "kind": "model",
        "type": "SingleTaskGP",
        "params": {"train_X": {"$ref": "X"}, "train_Y": {"$ref": "Y"}},
    }


def _acquisition_config(model):
    return {
        "version": 1,
        "kind": "acquisition",
        "type": "LogExpectedImprovement",
        "params": {"model": model, "best_f": 1.0, "maximize": True},
    }


def _data():
    X = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
    return {"X": X, "Y": X.sin()}


def test_configuration_roundtrip_and_native_model():
    config = _model_config()
    restored = validate_config(json.loads(json.dumps(config)))
    assert restored == config
    assert restored is not config
    refs = _data()
    model = build_component(restored, references=refs)
    assert type(model) is SingleTaskGP
    direct = SingleTaskGP(refs["X"], refs["Y"])
    direct.load_state_dict(model.state_dict())
    torch.testing.assert_close(model.posterior(refs["X"]).mean, direct.posterior(refs["X"]).mean)


def test_nested_component_and_runtime_reference():
    refs = _data()
    nested = build_component(_acquisition_config(_model_config()), references=refs)
    assert type(nested) is LogExpectedImprovement
    assert type(nested.model) is SingleTaskGP
    model = build_component(_model_config(), references=refs)
    acq = build_component(_acquisition_config({"$ref": "model"}), references={"model": model})
    assert acq.model is model


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("version", True, "version"),
        ("version", 2, "version"),
        ("type", "os.system", "unsupported"),
        ("kind", "optimizer", "unsupported"),
        ("params", {}, "missing fields"),
        ("params", {"train_X": 1, "train_Y": 2}, "expected an object"),
        ("extra", True, "unknown fields"),
    ],
)
def test_invalid_config(field, value, message):
    config = _model_config()
    config[field] = value
    with pytest.raises(ConfigurationError, match=message):
        validate_config(config)


def test_reject_unknown_parameter_and_untrusted_objects():
    config = _model_config()
    config["params"]["mean_module"] = {"type": "os.system"}
    with pytest.raises(ConfigurationError, match="unknown fields"):
        validate_config(config)
    config = _model_config()
    config["params"]["train_X"] = {"$ref": "X", "code": "exec"}
    with pytest.raises(ConfigurationError, match="unknown fields"):
        validate_config(config)
    config = _model_config()
    config["params"]["train_X"] = object()
    with pytest.raises(ConfigurationError, match="expected an object"):
        validate_config(config)


def test_runtime_references_and_numeric_types():
    with pytest.raises(ConfigurationError, match="missing runtime reference"):
        build_component(_model_config())
    with pytest.raises(ConfigurationError, match="Tensor"):
        build_component(_model_config(), references={"X": [1], "Y": [2]})
    config = _acquisition_config({"$ref": "model"})
    with pytest.raises(ConfigurationError, match="BoTorch Model"):
        build_component(config, references={"model": object()})
    for value in (True, float("nan"), float("inf"), "1"):
        config["params"]["best_f"] = value
        with pytest.raises(ConfigurationError, match="finite number"):
            validate_config(config)


def test_wrong_nested_kind_and_schema():
    config = _acquisition_config(_acquisition_config({"$ref": "model"}))
    with pytest.raises(ConfigurationError, match="expected component kind"):
        validate_config(config)
    assert list_configurable_components("model") == ("SingleTaskGP",)
    schema = configuration_schema("acquisition", "LogExpectedImprovement")
    json.dumps(schema, allow_nan=False)
    params = schema["properties"]["params"]
    assert params["additionalProperties"] is False
    assert params["required"] == ["best_f", "model"]
    assert len(params["properties"]["model"]["oneOf"]) == 2
    with pytest.raises(ConfigurationError, match="unsupported"):
        configuration_schema("model", "unknown")
