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
        ("params", {"train_X": 1, "train_Y": 2}, "expected a numeric array"),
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
    config["params"]["unknown_module"] = {"type": "os.system"}
    with pytest.raises(ConfigurationError, match="unknown fields"):
        validate_config(config)
    config = _model_config()
    config["params"]["train_X"] = {"$ref": "X", "code": "exec"}
    with pytest.raises(ConfigurationError, match="unknown fields"):
        validate_config(config)
    config = _model_config()
    config["params"]["train_X"] = object()
    with pytest.raises(ConfigurationError, match="expected a numeric array"):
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
    assert "SingleTaskGP" in list_configurable_components("model")
    schema = configuration_schema("acquisition", "LogExpectedImprovement")
    json.dumps(schema, allow_nan=False)
    params = schema["properties"]["params"]
    assert params["additionalProperties"] is False
    assert params["required"] == ["best_f", "model"]
    assert len(params["properties"]["model"]["oneOf"]) == 1 + len(
        list_configurable_components("model")
    )
    with pytest.raises(ConfigurationError, match="unsupported"):
        configuration_schema("model", "unknown")


def _component_config(kind, name, **params):
    return {"version": 1, "kind": kind, "type": name, "params": params}


def test_nested_kernel_mean_prior_and_transforms():
    from botorch.models.transforms.input import Normalize
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.kernels import AdditiveKernel, MaternKernel, RBFKernel, ScaleKernel
    from gpytorch.likelihoods import GaussianLikelihood
    from gpytorch.means import ConstantMean
    from gpytorch.priors import GammaPrior

    prior = _component_config("prior", "GammaPrior", concentration=2.0, rate=1.0)
    kernel = _component_config(
        "kernel",
        "ScaleKernel",
        base_kernel=_component_config(
            "kernel",
            "AdditiveKernel",
            kernels=[
                _component_config("kernel", "MaternKernel", nu=2.5, lengthscale_prior=prior),
                _component_config("kernel", "RBFKernel"),
            ],
        ),
    )
    config = _model_config()
    config["params"].update(
        covar_module=kernel,
        mean_module=_component_config("mean", "ConstantMean"),
        likelihood=_component_config("likelihood", "GaussianLikelihood"),
        input_transform=_component_config("input_transform", "Normalize", d=1),
        outcome_transform=_component_config("outcome_transform", "Standardize", m=1),
    )
    refs = _data()
    model = build_component(config, references=refs)
    assert isinstance(model.covar_module, ScaleKernel)
    assert isinstance(model.covar_module.base_kernel, AdditiveKernel)
    first, second = model.covar_module.base_kernel.kernels
    assert isinstance(first, MaternKernel)
    assert isinstance(first.lengthscale_prior, GammaPrior)
    assert isinstance(second, RBFKernel)
    assert isinstance(model.mean_module, ConstantMean)
    assert isinstance(model.likelihood, GaussianLikelihood)
    assert isinstance(model.input_transform, Normalize)
    assert isinstance(model.outcome_transform, Standardize)
    assert torch.isfinite(model.posterior(refs["X"]).mean).all()


@pytest.mark.parametrize(
    ("name", "params", "classes"),
    [
        ("BinarySingleTaskGPClassifier", {}, 2),
        ("MulticlassSingleTaskGPClassifier", {"num_classes": 3}, 3),
        ("OrdinalSingleTaskGPClassifier", {"num_classes": 3}, 3),
    ],
)
def test_classification_native_types(name, params, classes):
    from robotorchan.models import get_model_class

    refs = _data()
    refs["Y"] = torch.arange(5) % classes
    config = _component_config(
        "model", name, train_X={"$ref": "X"}, train_Y={"$ref": "Y"}, **params
    )
    model = build_component(config, references=refs)
    assert type(model) is get_model_class(name)
    assert model.num_classes == classes
    assert model.predict_proba(refs["X"]).shape == (5, classes)


def test_mixed_model_and_explicit_null():
    from robotorchan.models import MixedSingleTaskGP

    refs = _data()
    refs["X"] = torch.cat((refs["X"], (torch.arange(5) % 2).double().unsqueeze(-1)), dim=-1)
    config = _component_config(
        "model",
        "MixedSingleTaskGP",
        train_X={"$ref": "X"},
        train_Y={"$ref": "Y"},
        cat_dims=[1],
        outcome_transform=None,
    )
    model = build_component(config, references=refs)
    assert type(model) is MixedSingleTaskGP
    assert model.cat_dims == (1,)
    assert getattr(model, "outcome_transform", None) is None


def test_recursive_schema_and_invalid_composition():
    schema = configuration_schema("kernel", "ScaleKernel")
    assert "kernel.ScaleKernel" in schema["$defs"]
    json.dumps(schema, allow_nan=False)
    config = _component_config("kernel", "AdditiveKernel", kernels=[])
    with pytest.raises(ConfigurationError, match="nonempty component array"):
        validate_config(config)
    config["params"]["kernels"] = [_component_config("mean", "ZeroMean")]
    with pytest.raises(ConfigurationError, match="expected component kind"):
        validate_config(config)
    config = _model_config()
    config["params"]["covar_module"] = {"$ref": "wrong"}
    with pytest.raises(ConfigurationError, match="Kernel"):
        build_component(config, references={**_data(), "wrong": object()})


def test_integer_values_are_not_booleans():
    config = _component_config("input_transform", "Normalize", d=True)
    with pytest.raises(ConfigurationError, match="expected an integer"):
        validate_config(config)


def test_literal_training_data_and_inducing_points():
    config = _component_config(
        "model",
        "SingleTaskGP",
        train_X=[[0.0], [0.5], [1.0]],
        train_Y=[[0.0], [0.25], [1.0]],
    )
    model = build_component(config)
    X = torch.tensor(config["params"]["train_X"], dtype=torch.double)
    Y = torch.tensor(config["params"]["train_Y"], dtype=torch.double)
    direct = SingleTaskGP(X, Y)
    direct.load_state_dict(model.state_dict())
    torch.testing.assert_close(model.posterior(X).mean, direct.posterior(X).mean)
    assert model.raw_train_X.dtype == torch.double
    config["type"] = "SingleTaskVariationalGP"
    config["params"]["inducing_points"] = [[0.0], [1.0]]
    model = build_component(config)
    assert model.raw_train_X.dtype == torch.double


@pytest.mark.parametrize(
    ("name", "params", "classes"),
    [
        ("BinarySingleTaskGPClassifier", {}, 2),
        ("MulticlassSingleTaskGPClassifier", {"num_classes": 3}, 3),
        ("OrdinalSingleTaskGPClassifier", {"num_classes": 3}, 3),
    ],
)
def test_literal_classification_labels(name, params, classes):
    config = _component_config(
        "model",
        name,
        train_X=[[0.0], [0.25], [0.5], [0.75], [1.0]],
        train_Y=[i % classes for i in range(5)],
        **params,
    )
    model = build_component(config)
    assert model.num_classes == classes
    assert model.predict_proba(model.raw_train_X).shape == (5, classes)


@pytest.mark.parametrize("value", [[[1], [2, 3]], [True], [float("inf")], ["1"], [2**54]])
def test_invalid_literal_tensors(value):
    config = _model_config()
    config["params"]["train_X"] = value
    with pytest.raises(ConfigurationError):
        validate_config(config)


def test_literal_tensor_schema_and_runtime_reference():
    schema = configuration_schema("model", "SingleTaskGP")
    assert "numeric_tensor_array" in schema["$defs"]
    refs = _data()
    config = _model_config()
    config["params"]["train_Y"] = refs["Y"].tolist()
    model = build_component(config, references=refs)
    torch.testing.assert_close(model.raw_train_X, refs["X"])
