"""Cooperative optimization run control."""

import pytest

from robotorchan.study import create_study
from robotorchan.study.trial import TrialState


def _study():
    return create_study(search_space={"x": (0.0, 1.0)}, n_initial_trials=20, seed=17)


def test_stop_callback_and_resume():
    study = _study()

    def stop(current, trial):
        assert current.is_running
        assert trial.state is TrialState.COMPLETE
        current.stop()

    study.optimize(lambda t: t.params["x"], 10, callbacks=[stop])
    assert len(study.trials) == 1
    assert study.stop_reason == "requested"
    assert not study.is_running
    study.optimize(lambda t: t.params["x"], max_evaluations=2)
    assert len(study.trials) == 3
    assert study.stop_reason == "max_evaluations"


def test_timeout(monkeypatch):
    study = _study()
    clock = [0.0]
    monkeypatch.setattr("robotorchan.study.study.monotonic", lambda: clock[0])

    def objective(trial):
        clock[0] += 2.0
        return trial.params["x"]

    study.optimize(objective, 10, timeout=1.0)
    assert len(study.trials) == 1
    assert study.trials[0].state is TrialState.COMPLETE
    assert study.stop_reason == "timeout"
    study.optimize(objective, 10, timeout=0)
    assert len(study.trials) == 1


@pytest.mark.parametrize("timeout", [-1, float("inf"), float("nan"), True, "1"])
def test_invalid_timeout(timeout):
    study = _study()
    with pytest.raises(ValueError, match="timeout"):
        study.optimize(lambda t: 1.0, 1, timeout=timeout)
    assert not study.trials
    assert study.stop_reason is None


def test_error_cleanup():
    study = _study()

    def objective(trial):
        raise ValueError("failure")

    with pytest.raises(ValueError, match="failure"):
        study.optimize(objective, 1)
    assert not study.is_running
    assert study.stop_reason == "error"
    assert study.trials[0].state is TrialState.FAIL
    with pytest.raises(RuntimeError, match="active optimize"):
        study.stop()
    study.optimize(lambda t: 1.0, max_evaluations=1)
    assert study.stop_reason == "max_evaluations"


def test_nested_optimize_rejected():
    study = _study()

    def callback(current, trial):
        with pytest.raises(RuntimeError, match="Nested optimize"):
            current.optimize(lambda t: 1.0, 1)

    study.optimize(lambda t: 1.0, max_evaluations=1, callbacks=[callback])
    assert len(study.trials) == 1
