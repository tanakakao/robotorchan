"""Temporal metadata on the existing Study trial lifecycle."""

import pytest

from robotorchan.study import create_study


def test_timed_scalar_trial_availability_and_restore():
    study = create_study(search_space={"x": (0.0, 1.0)})
    trial = study.add_trial({"x": 0.5}, decision_time=1.0, evaluation_time=2.0)
    running = study.start_trial(trial.number)
    with pytest.raises(ValueError, match="availability time"):
        study.tell(running, 4.0)
    with pytest.raises(ValueError, match="valid time"):
        study.tell(running, 4.0, available_time=1.5)
    done = study.tell(running, 4.0, available_time=3.0)
    assert not study.available_trials(2.9)
    assert study.available_trials(3.0) == (done,)
    restored = create_study(search_space={"x": (0.0, 1.0)}, initial_trials=[done])
    assert restored.available_trials(3.0) == (done,)


def test_timed_trial_rejects_reversed_clocks():
    study = create_study(search_space={"x": (0.0, 1.0)})
    with pytest.raises(ValueError, match="must not precede"):
        study.add_trial({"x": 0.5}, decision_time=2.0, evaluation_time=1.0)
    assert not study.trials
