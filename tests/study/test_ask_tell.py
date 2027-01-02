"""Focused Study ask/tell and configurable candidate-generation tests."""

import pytest

from robotorchan.study import TrialState, create_study
from robotorchan.workflow import ProblemSpec, recommend


def test_sobol_ask_tell_and_reproducibility() -> None:
    first = create_study(search_space={"x": (0.0, 1.0)}, seed=7)
    second = create_study(search_space={"x": (0.0, 1.0)}, seed=7)
    a = first.ask()
    b = second.ask()
    assert a.params == b.params
    assert a.state is TrialState.RUNNING
    assert 0 <= a.params["x"] <= 1
    completed = first.tell(a, 0.5)
    assert completed.state is TrialState.COMPLETE
    assert completed.value == 0.5
    with pytest.raises(ValueError, match="RUNNING"):
        first.tell(a, 0.7)


def test_study_rejects_unsupported_settings() -> None:
    with pytest.raises(ValueError, match="direction"):
        create_study(search_space={"x": (0.0, 1.0)}, direction="invalid")
    with pytest.raises(ValueError, match="n_initial_trials"):
        create_study(search_space={"x": (0.0, 1.0)}, n_initial_trials=-1)


def test_default_gp_acquisition_optimizer_loop() -> None:
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        n_initial_trials=3,
        seed=3,
        optimizer_kwargs={"num_restarts": 2, "raw_samples": 16},
    )
    for _ in range(4):
        trial = study.ask()
        study.tell(trial, -((trial.params["x"] - 0.3) ** 2))
    assert len(study.trials) == 4
    assert all(trial.state is TrialState.COMPLETE for trial in study.trials)


def test_named_model_and_acquisition_ask_tell() -> None:
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        model="SingleTaskGP",
        acquisition="qLogExpectedImprovement",
        optimizer="sobol",
        optimizer_kwargs={"raw_samples": 16, "seed": 17},
        n_initial_trials=3,
        seed=17,
    )
    for _ in range(3):
        trial = study.ask()
        study.tell(trial, -((trial.params["x"] - 0.6) ** 2))
    trials = study.ask_batch(2)
    assert len(trials) == 2
    for trial in trials:
        assert 0.0 <= trial.params["x"] <= 1.0
        study.tell(trial, -((trial.params["x"] - 0.6) ** 2))
    assert len(study.trials) == 5


def test_invalid_factory_names_fail_before_initial_trials() -> None:
    for kwargs in ({"model": "unknown"}, {"acquisition": "unknown"}):
        with pytest.raises(KeyError):
            create_study(search_space={"x": (0.0, 1.0)}, **kwargs)


def test_named_search_strategy_ask_tell() -> None:
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        model="SingleTaskGP",
        acquisition="qLogExpectedImprovement",
        optimizer="SobolSearchStrategy",
        optimizer_kwargs={"num_samples": 16, "seed": 17},
        n_initial_trials=3,
        seed=17,
    )
    for _ in range(3):
        trial = study.ask()
        study.tell(trial, -((trial.params["x"] - 0.6) ** 2))
    for trial in study.ask_batch(2):
        assert 0.0 <= trial.params["x"] <= 1.0
        study.tell(trial, -((trial.params["x"] - 0.6) ** 2))
    assert len(study.trials) == 5


@pytest.mark.parametrize("name", ["unknown", "optimize_vector_nsga2"])
def test_study_rejects_unsupported_optimizer_names(name: str) -> None:
    with pytest.raises(ValueError, match="scalar dispatcher"):
        create_study(search_space={"x": (0.0, 1.0)}, optimizer=name)


def test_study_from_selected_recommendation() -> None:
    (selection,) = recommend(
        ProblemSpec(purpose="bayesian_optimization"),
        model="SingleTaskGP",
        acquisition="qLogExpectedImprovement",
        optimizer="sobol",
    )
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        recommendation=selection,
        optimizer_kwargs={"raw_samples": 16, "seed": 17},
        n_initial_trials=3,
        seed=17,
    )
    for _ in range(3):
        trial = study.ask()
        study.tell(trial, -((trial.params["x"] - 0.6) ** 2))
    for trial in study.ask_batch(2):
        study.tell(trial, -((trial.params["x"] - 0.6) ** 2))
    assert len(study.trials) == 5
    with pytest.raises(ValueError, match="explicit component"):
        create_study(search_space={"x": (0.0, 1.0)}, recommendation=selection, optimizer="ga")


def test_study_rejects_classification_recommendation() -> None:
    (selection,) = recommend(
        ProblemSpec(purpose="active_learning", observation_kind="binary"),
        model="BinarySingleTaskGPClassifier",
        acquisition="qPredictiveEntropy",
        optimizer="sobol",
    )
    with pytest.raises(ValueError, match="incompatible with scalar Study"):
        create_study(search_space={"x": (0.0, 1.0)}, recommendation=selection)
