"""Portable scalar Study configuration and native workflow compatibility."""

import json

import pytest

from robotorchan.configuration import (
    ConfigurationError,
    build_component,
    check_workflow_config,
    configuration_schema,
    validate_config,
)
from robotorchan.study import Study, create_study
from robotorchan.workflow import ProblemSpec, check_compatibility


def _config(kind, name, /, **params):
    return {"version": 1, "kind": kind, "type": name, "params": params}


def _study_config():
    return _config(
        "study",
        "Study",
        search_space=_config("search_space", "SearchSpace", bounds={"x": [0, 1]}),
        model={"type": "SingleTaskGP"},
        acquisition={"type": "qLogExpectedImprovement"},
        optimizer={"type": "sobol", "params": {"raw_samples": 32, "seed": 7}},
        n_initial_trials=2,
        seed=7,
    )


def test_problem_compatibility_native_parity():
    config = _config("problem", "ProblemSpec", purpose="bayesian_optimization")
    selection = {
        "model": "SingleTaskGP",
        "acquisition": "qLogExpectedImprovement",
        "optimizer": "sobol",
    }
    spec = build_component(config)
    assert type(spec) is ProblemSpec
    assert check_workflow_config(config, **selection) == check_compatibility(spec, **selection)


def test_study_initial_ask_tell_parity():
    study = build_component(json.loads(json.dumps(_study_config())))
    direct = create_study(
        search_space={"x": (0, 1)},
        model="SingleTaskGP",
        acquisition="qLogExpectedImprovement",
        optimizer="sobol",
        optimizer_kwargs={"raw_samples": 32, "seed": 7},
        n_initial_trials=2,
        seed=7,
    )
    assert type(study) is Study
    for _ in range(2):
        a, b = study.ask(), direct.ask()
        assert a.params == b.params
        study.tell(a, a.params["x"])
        direct.tell(b, b.params["x"])
    assert study.best_value == direct.best_value
    trial = study.ask()
    assert 0 <= trial.params["x"] <= 1
    study.tell(trial, trial.params["x"])
    assert len(study.trials) == 3


def test_mixed_search_space():
    config = _study_config()
    config["params"]["search_space"]["params"]["bounds"] = {
        "temperature": [20, 100],
        "count": {"type": "integer", "lower": 1, "upper": 5},
        "material": {"type": "categorical", "values": [0, 2, 4]},
    }
    config["params"]["model"] = {"type": "MixedSingleTaskGP"}
    study = build_component(config)
    trial = study.ask()
    assert trial.params["count"].is_integer()
    assert trial.params["material"] in (0, 2, 4)


@pytest.mark.parametrize(
    ("section", "parameter", "value"),
    [
        ("model", "train_X", [[0.0]]),
        ("acquisition", "best_f", 1.0),
        ("optimizer", "q", 2),
        ("optimizer", "bounds", [[0.0], [1.0]]),
    ],
)
def test_study_owned_parameters_rejected(section, parameter, value):
    config = _study_config()
    config["params"][section].setdefault("params", {})[parameter] = value
    with pytest.raises(ConfigurationError, match="unknown fields"):
        validate_config(config)


def test_study_schema_and_incompatible_selection():
    config = _study_config()
    json.dumps(configuration_schema("study", "Study"), allow_nan=False)
    config["params"]["model"]["type"] = "BinarySingleTaskGPClassifier"
    with pytest.raises(ConfigurationError, match="unsupported scalar Study"):
        validate_config(config)
