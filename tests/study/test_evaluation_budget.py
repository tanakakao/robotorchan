"""BO iteration limits are independent of initialization and evaluation budgets."""

from math import sin, tau

import pytest

from robotorchan.study import Categorical, Continuous, Study, TrialState, create_study


def _study(n_initial_trials=5, **kwargs):
    return create_study(
        search_space={"x": Continuous(0, 1)},
        n_initial_trials=n_initial_trials,
        seed=17,
        optimizer="sobol",
        optimizer_kwargs={"raw_samples": 16, "seed": 17},
        **kwargs,
    )


def _objective(trial):
    return sin(tau * trial.params["x"])


def _batch_sizes(study):
    return [t.batch_size for t in study.trials if t.batch_index == 0 and t.batch_id is not None]


def test_ten_bo_iterations_of_three_with_five_initial_observations():
    study = _study()
    study.optimize(_objective, n_trials=10, q=3)
    assert len(study.trials) == 35
    assert _batch_sizes(study) == [3, 2] + [3] * 10
    assert all(t.generation["fit"] == "initial" for t in study.trials[:5])
    assert all(t.generation["fit"] != "initial" for t in study.trials[5:])
    assert study.stop_reason == "n_trials"
    assert all(t.state is TrialState.COMPLETE for t in study.trials)


def test_mixed_botorch_batches():
    study = create_study(
        search_space={"x": Continuous(0, 1), "cat": Categorical([0, 1, 2])},
        n_initial_trials=3,
        seed=17,
        optimizer="botorch",
        optimizer_kwargs={"raw_samples": 16, "num_restarts": 2},
    )
    study.optimize(lambda t: _objective(t) + 0.1 * t.params["cat"], n_trials=2, q=3)
    assert len(study.trials) == 9
    assert _batch_sizes(study) == [3, 3, 3]
    assert all(t.params["cat"] in (0, 1, 2) for t in study.trials)
    assert all(t.generation["fit"] != "initial" for t in study.trials[3:])


@pytest.mark.parametrize(
    "iterations,cap,expected_batches,reason",
    [
        (10, 4, [3, 1], "max_evaluations"),
        (10, 10, [3, 2, 3, 2], "max_evaluations"),
        (None, 10, [3, 2, 3, 2], "max_evaluations"),
        (1, 20, [3, 2, 3], "n_trials"),
        (1, 8, [3, 2, 3], "max_evaluations"),
        (0, None, [3, 2], "n_trials"),
        (0, 3, [3], "max_evaluations"),
        (None, 0, [], "max_evaluations"),
    ],
)
def test_limits(iterations, cap, expected_batches, reason):
    study = _study()
    study.optimize(_objective, n_trials=iterations, max_evaluations=cap, q=3)
    assert _batch_sizes(study) == expected_batches
    assert len(study.trials) == sum(expected_batches)
    assert study.stop_reason == reason


def test_resume_fills_only_deficit_then_uses_per_call_budget():
    study = _study()
    study.optimize(_objective, max_evaluations=2)
    restored = _study(initial_trials=study.trials)
    restored.optimize(_objective, n_trials=1, q=2)
    assert len(restored.trials) == 7
    assert _batch_sizes(restored) == [1, 1, 2, 1, 2]
    restored.optimize(_objective, n_trials=3, q=2, max_evaluations=3)
    assert len(restored.trials) == 10
    assert _batch_sizes(restored)[-2:] == [2, 1]
    assert restored.stop_reason == "max_evaluations"


def test_zero_initial_observations_with_history():
    study = _study(0)
    with pytest.raises(ValueError, match="completed trial"):
        study.optimize(_objective, n_trials=1)
    for x in (0.2, 0.8):
        trial = study.add_trial({"x": x})
        study.tell(study.start_trial(trial.number), _objective(trial))
    study.optimize(_objective, n_trials=2)
    assert len(study.trials) == 4
    assert _batch_sizes(study) == [1, 1]
    assert all(t.generation["fit"] != "initial" for t in study.trials[2:])
    assert study.stop_reason == "n_trials"


def test_without_cap_failed_initialization_stops_and_resumes():
    study = _study(3)

    def objective(trial):
        if trial.number == 0:
            raise RuntimeError("failed observation")
        return _objective(trial)

    study.optimize(objective, n_trials=2, q=2, catch=(RuntimeError,))
    assert len(study.trials) == 3
    assert study.stop_reason == "initialization_incomplete"
    assert study.trials[0].state is TrialState.FAIL
    study.optimize(objective, n_trials=2, q=2)
    assert len(study.trials) == 8
    assert _batch_sizes(study) == [2, 1, 1, 2, 2]
    assert study.stop_reason == "n_trials"


def test_with_cap_failures_count_in_both_phases():
    study = _study(3)

    def objective(trial):
        if trial.number in (0, 4):
            raise RuntimeError("failed observation")
        return _objective(trial)

    study.optimize(objective, n_trials=10, q=2, max_evaluations=7, catch=(RuntimeError,))
    assert len(study.trials) == 7
    assert _batch_sizes(study) == [2, 2, 2, 1]
    assert [t.number for t in study.trials if t.state is TrialState.FAIL] == [0, 4]
    assert study.stop_reason == "max_evaluations"


@pytest.mark.parametrize("name", ["n_trials", "max_evaluations"])
@pytest.mark.parametrize("value", [-1, True, 1.5, "3"])
def test_invalid_limits(name, value):
    study = _study()
    with pytest.raises(ValueError, match=name):
        study.optimize(_objective, **{name: value})
    assert not study.trials


def test_missing_limits():
    study = _study()
    with pytest.raises(ValueError, match="Specify n_trials or max_evaluations"):
        study.optimize(_objective)
    assert not study.trials


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_invalid_initial_target(value):
    with pytest.raises(ValueError, match="n_initial_trials"):
        _study(value)


def test_limits_belong_to_optimize_not_study():
    with pytest.raises(TypeError, match="max_evaluations"):
        _study(max_evaluations=10)
    assert "max_evaluations" in Study.optimize.__annotations__


def test_bo_batch_finishes_before_stop_request_takes_effect():
    study = _study(3)
    observed = []

    def callback(current, trial):
        observed.append(trial.number)
        if trial.generation["fit"] != "initial":
            current.stop()

    study.optimize(_objective, n_trials=10, q=3, callbacks=[callback])
    assert observed == list(range(6))
    assert _batch_sizes(study) == [3, 3]
    assert study.stop_reason == "requested"


def test_failed_bo_batch_consumes_one_iteration():
    study = _study(2)

    def objective(trial):
        if trial.generation["fit"] != "initial":
            raise RuntimeError("failed BO evaluation")
        return _objective(trial)

    study.optimize(objective, n_trials=2, q=3, catch=(RuntimeError,))
    assert len(study.trials) == 8
    assert _batch_sizes(study) == [2, 3, 3]
    assert all(t.state is TrialState.FAIL for t in study.trials[2:])
    assert study.stop_reason == "n_trials"


def test_budget_bounds_total_initial_failures():
    study = _study(3)

    def objective(trial):
        raise RuntimeError("no successful observations")

    study.optimize(objective, max_evaluations=7, q=3, catch=(RuntimeError,))
    assert _batch_sizes(study) == [3, 3, 1]
    assert len(study.trials) == 7
    assert all(t.state is TrialState.FAIL for t in study.trials)
    assert study.stop_reason == "max_evaluations"
