"""Versioned descriptor and observation-history replay contracts."""

import json

import pytest

from robotorchan.configuration import ConfigurationError, build_component
from robotorchan.reproducibility import (
    configuration_digest,
    load_configuration,
    load_study_history,
    reference_names,
    restore_study,
    save_configuration,
    save_study_history,
    trial_from_record,
    trial_to_record,
)
from robotorchan.study.trial import Trial, TrialState


def _config(kind, name, /, **params):
    return {"version": 1, "kind": kind, "type": name, "params": params}


def _study_config():
    return _config(
        "study",
        "Study",
        search_space=_config("search_space", "SearchSpace", bounds={"x": [0, 1], "y": [0, 2]}),
        model={"type": "SingleTaskGP"},
        acquisition={"type": "qLogExpectedImprovement"},
        optimizer={"type": "sobol", "params": {"raw_samples": 32, "seed": 7}},
        n_initial_trials=2,
        seed=7,
    )


def test_configuration_roundtrip_preserves_dimension_order(tmp_path):
    config = _study_config()
    path = tmp_path / "config.json"
    save_configuration(path, config)
    loaded = load_configuration(path)
    assert loaded == config
    assert configuration_digest(loaded) == configuration_digest(config)
    bounds = loaded["params"]["search_space"]["params"]["bounds"]
    loaded["params"]["search_space"]["params"]["bounds"] = dict(reversed(list(bounds.items())))
    assert configuration_digest(loaded) != configuration_digest(config)


def test_trial_history_restore_and_continue(tmp_path):
    config = _study_config()
    study = build_component(config)
    for _ in range(2):
        trial = study.ask()
        study.tell(trial, trial.params["x"])
    path = tmp_path / "history.json"
    save_study_history(path, config, study)
    record = load_study_history(path)
    assert record["replay_mode"] == "observations_only"
    assert record["config"]["params"]["seed"] == 7
    assert "torch" in record["environment"]["packages"]
    restored = restore_study(path)
    assert restored.trials == study.trials
    assert restored.best_value == study.best_value
    trial = restored.ask()
    assert trial.number == 2
    restored.tell(trial, trial.params["x"])
    assert len(restored.trials) == 3


def test_trial_snapshot_roundtrip_and_strict_types():
    trial = Trial(number=4, params={"x": 0.1}, state=TrialState.COMPLETE, value=0.2)
    record = trial_to_record(trial)
    assert trial_from_record(json.loads(json.dumps(record))) == trial
    record["value"] = True
    with pytest.raises(ConfigurationError, match="Invalid trial value"):
        trial_from_record(record)


def test_reference_manifest(tmp_path):
    config = _config(
        "model",
        "SingleTaskGP",
        train_X={"$ref": "X"},
        train_Y={"$ref": "Y"},
    )
    path = tmp_path / "model.json"
    save_configuration(path, config)
    assert reference_names(load_configuration(path)) == ("X", "Y")


@pytest.mark.parametrize("text", ['{"version": 1, "version": 1}', '{"version": NaN}'])
def test_invalid_json_rejected(tmp_path, text):
    path = tmp_path / "invalid.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_configuration(path)


def test_history_checksum_and_version(tmp_path):
    config = _study_config()
    path = tmp_path / "history.json"
    save_study_history(path, config, build_component(config))
    record = load_study_history(path)
    record["config"]["params"]["seed"] = 8
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="checksum"):
        load_study_history(path)
    record["schema_version"] = True
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="version"):
        load_study_history(path)


def test_batch_snapshot_roundtrip():
    trial = Trial(number=4, params={"x": 0.1}, batch_id=2, batch_index=1, batch_size=3)
    record = trial_to_record(trial)
    assert trial_from_record(json.loads(json.dumps(record))) == trial
    record.pop("batch_index")
    with pytest.raises(ConfigurationError, match="Invalid trial record fields"):
        trial_from_record(record)
