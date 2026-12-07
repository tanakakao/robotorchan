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


def test_timed_ask_fixes_time_and_filters_history(monkeypatch):
    study = create_study(
        search_space={"x": (0.0, 1.0), "t": (0.0, 10.0)},
        context_names=("t",),
        seed=7,
    )
    first = study.ask(decision_time=0.0, evaluation_time=1.0, time_name="t")
    study.tell(first, 2.0, available_time=4.0)
    second = study.ask(decision_time=1.0, evaluation_time=2.0, time_name="t")
    study.tell(second, 3.0, available_time=2.5)
    seen = []

    def propose(completed, *, q, fixed_features, **kwargs):
        seen.append((completed, kwargs["pending"]))
        assert fixed_features == {1: 3.0}
        return [{"x": 0.5, "t": 3.0}] * q

    monkeypatch.setattr(study._generator, "propose_batch", propose)
    batch = study.ask_batch(2, decision_time=3.0, evaluation_time=3.0, time_name="t")
    assert all(trial.params["t"] == trial.evaluation_time == 3.0 for trial in batch)
    assert [t.number for t in seen[0][0]] == [second.number]
    assert [t.number for t in seen[0][1]] == [first.number]
    with pytest.raises(ValueError, match="requires timed ask"):
        study.ask(context={"t": 4.0})


def test_timed_ask_rejects_time_as_free_decision():
    study = create_study(search_space={"x": (0.0, 1.0), "t": (0.0, 10.0)})
    with pytest.raises(ValueError, match="configured context"):
        study.ask(decision_time=0.0, evaluation_time=1.0, time_name="t")
    assert not study.trials
