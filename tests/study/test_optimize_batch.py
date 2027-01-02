"""Joint batch execution and cooperative run control."""

import pytest

from robotorchan.study import TargetStopping, create_study
from robotorchan.study.trial import TrialState


def _study():
    return create_study(search_space={"x": (0.0, 1.0)}, n_initial_trials=20, seed=17)


def test_batch_sizes_and_callbacks():
    study = _study()
    seen = []

    def callback(current, trial):
        seen.append(trial.number)

    study.optimize(lambda t: t.params["x"], max_evaluations=7, q=3, callbacks=[callback])
    assert seen == list(range(7))
    assert [t.batch_id for t in study.trials] == [0, 0, 0, 1, 1, 1, 2]
    assert [t.batch_size for t in study.trials] == [3, 3, 3, 3, 3, 3, 1]
    assert study.stop_reason == "max_evaluations"


def test_stop_finishes_batch():
    study = _study()
    study.optimize(lambda t: 1.0, 10, q=3, stopping=[TargetStopping(1.0)])
    assert len(study.trials) == 3
    assert all(t.state is TrialState.COMPLETE for t in study.trials)
    assert study.stop_reason == "criterion"


def test_timeout_finishes_batch(monkeypatch):
    study = _study()
    clock = [0.0]
    monkeypatch.setattr("robotorchan.study.study.monotonic", lambda: clock[0])

    def objective(trial):
        clock[0] += 1.0
        return 1.0

    study.optimize(objective, 10, q=3, timeout=0.5)
    assert len(study.trials) == 3
    assert study.stop_reason == "timeout"


def test_uncaught_error_cleans_batch():
    study = _study()

    def objective(trial):
        if trial.batch_index == 1:
            raise ValueError("failure")
        return 1.0

    with pytest.raises(ValueError, match="failure"):
        study.optimize(objective, 10, q=3)
    assert [t.state for t in study.trials] == [
        TrialState.COMPLETE,
        TrialState.FAIL,
        TrialState.FAIL,
    ]
    assert study.stop_reason == "error"
    assert not study.is_running


@pytest.mark.parametrize("q", [0, -1, True, 1.5])
def test_invalid_q(q):
    study = _study()
    with pytest.raises(ValueError, match="q must"):
        study.optimize(lambda t: 1.0, 3, q=q)
    assert not study.trials
