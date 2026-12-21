"""External consumer proof: only public APIs and JSON-compatible messages."""

import json

import pytest
import torch

from robotorchan.configuration import (
    ConfigurationError,
    build_component,
    configuration_schema,
    list_configurable_components,
    list_configuration_kinds,
    validate_config,
)
from robotorchan.discovery import describe_component
from robotorchan.reproducibility import (
    reference_names,
    restore_study,
    save_study_history,
    trial_to_record,
)


def _wire(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _descriptor(kind, name, /, **params):
    return {"version": 1, "kind": kind, "type": name, "params": params}


def test_external_schema_catalog():
    catalog = _wire(
        {
            kind: list_configurable_components(kind) for kind in list_configuration_kinds()
        }
    )
    assert "Study" in catalog["study"]
    assert "SingleTaskGP" in catalog["model"]
    assert "propagate_uncertainty" in catalog["analysis"]
    info = _wire(describe_component("model", "SingleTaskGP"))
    assert info["configuration_status"] == "supported"
    schema = _wire(configuration_schema("model", "SingleTaskGP"))
    assert schema["properties"]["params"]["required"] == ["train_X", "train_Y"]


def test_external_model_and_optimizer_messages():
    request = _wire(
        _descriptor(
            "model",
            "SingleTaskGP",
            train_X=[[0.0], [0.5], [1.0]],
            train_Y=[[0.0], [1.0], [0.0]],
        )
    )
    model = build_component(validate_config(request))
    model.fit(optimizer_kwargs={"options": {"maxiter": 3}})
    # The host, not a remote request, controls the reference mapping.
    references = {"fitted_model": model}
    acq_request = _wire(
        _descriptor(
            "acquisition",
            "qLogExpectedImprovement",
            model={"$ref": "fitted_model"},
            best_f=1.0,
            sampler=_descriptor("sampler", "SobolQMCNormalSampler", sample_shape=[16], seed=17),
        )
    )
    assert reference_names(acq_request) == ("fitted_model",)
    acq = build_component(acq_request, references=references)
    optimizer = build_component(
        _wire(
            _descriptor(
                "optimizer", "sobol", bounds=[[0.0], [1.0]], q=2, seed=17, raw_samples=16
            )
        )
    )
    candidates, scores = optimizer(acq_function=acq)
    response = _wire({"candidates": candidates.tolist(), "scores": scores.tolist()})
    assert len(response["candidates"]) == 2
    assert all(0 <= row[0] <= 1 for row in response["candidates"])
    assert torch.isfinite(scores).all()


def test_external_study_resume(tmp_path):
    request = _wire(
        _descriptor(
            "study",
            "Study",
            search_space=_descriptor("search_space", "SearchSpace", bounds={"x": [0, 1]}),
            model={"type": "SingleTaskGP"},
            acquisition={"type": "qLogExpectedImprovement"},
            optimizer={"type": "sobol", "params": {"raw_samples": 16, "seed": 17}},
            n_initial_trials=2,
            seed=17,
        )
    )
    study = build_component(request)
    for _ in range(2):
        proposal = _wire(trial_to_record(study.ask()))
        measurement = _wire({"number": proposal["number"], "value": proposal["params"]["x"]})
        study.tell(measurement["number"], measurement["value"])
    path = tmp_path / "history.json"
    save_study_history(path, request, study)
    restored = restore_study(path)
    assert restored.trials == study.trials
    proposal = _wire(trial_to_record(restored.ask()))
    assert proposal["number"] == 2
    restored.tell(proposal["number"], proposal["params"]["x"])
    assert len(restored.trials) == 3


def test_external_request_rejects_unknown_component_and_reference():
    with pytest.raises(ConfigurationError):
        build_component(_wire(_descriptor("model", "os.system")))
    request = _wire(
        _descriptor(
            "acquisition", "LogExpectedImprovement", model={"$ref": "missing"}, best_f=0.0
        )
    )
    with pytest.raises(ConfigurationError, match="missing runtime reference"):
        build_component(request)
