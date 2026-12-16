"""Temporal metadata on the existing Study trial lifecycle."""

import pytest
import torch

from robotorchan.models import create_model
from robotorchan.study import create_decoupled_proposer, create_study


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


def test_output_arrival_clocks_partial_completion_and_resume():
    def proposer(*args, **kwargs):
        raise AssertionError("External trial registration does not invoke the proposer.")

    kwargs = {
        "search_space": {"x": (0.0, 1.0), "t": (0.0, 10.0)},
        "context_names": ("t",),
        "output_names": ("a", "b"),
        "decoupled_proposer": proposer,
    }
    study = create_study(**kwargs)
    trial = study.add_trial(
        {"x": 0.5, "t": 2.0},
        evaluation_mask=("a", "b"),
        decision_time=1.0,
        evaluation_time=2.0,
    )
    study.start_trial(trial.number)
    with pytest.raises(ValueError, match="arrival times"):
        study.tell(trial, observations={"a": 2.0})
    study.tell(trial, observations={"a": 2.0}, output_available_times={"a": 3.0})
    assert study.available_observations(3.0, "a")[0].observations == {"a": 2.0}
    assert not study.available_observations(3.0, "b")
    restored = create_study(**kwargs, initial_trials=study.trials)
    done = restored.tell(trial, observations={"b": 4.0}, output_available_times={"b": 5.0})
    assert done.output_available_times == {"a": 3.0, "b": 5.0}
    assert not restored.available_observations(4.0, "b")
    assert restored.available_observations(4.0, "a")[0].observations == {"a": 2.0}
    assert restored.available_observations(5.0, "b")[0].observations == {"b": 4.0}
    frame = restored.trials_dataframe()
    assert frame.loc[0, "available_time:b"] == 5.0


def test_timed_model_based_ask_uses_only_arrived_values():
    seen = []

    def builder(X, Y, *, decision_time, time_dim, available_times):
        seen.append((X.clone(), Y.clone(), available_times.clone()))
        return create_model(
            "make_dynamic_gp",
            X,
            Y,
            decision_time=decision_time,
            time_dim=time_dim,
            available_times=available_times,
        )

    study = create_study(
        search_space={"x": (0.0, 1.0), "t": (0.0, 1.0)},
        context_names=("t",),
        model=builder,
        n_initial_trials=3,
        seed=11,
        optimizer="sobol",
        optimizer_kwargs={"optimizer_options": {"num_samples": 16}},
    )
    for i in range(4):
        t = i / 10
        trial = study.ask(decision_time=t, evaluation_time=t, time_name="t")
        arrival = 0.9 if i == 1 else t
        study.tell(trial, float(i), available_time=arrival)
    candidate = study.ask(decision_time=0.4, evaluation_time=0.5, time_name="t")
    assert candidate.params["t"] == 0.5
    assert len(seen) == 1
    X, Y, arrivals = seen[0]
    torch.testing.assert_close(Y[:, 0], Y.new_tensor([0.0, 2.0, 3.0]))
    assert (X[:, 1] <= 0.4).all()
    assert (arrivals <= 0.4).all()


def test_timed_decoupled_proposer_filters_outputs_and_reserves_budget(monkeypatch):
    from robotorchan.study import decoupled

    seen = []

    class Acquisition:
        def set_X_pending(self, X, *, X_pending_evaluation_mask):
            assert X.shape == (1, 2)
            assert X_pending_evaluation_mask.tolist() == [[False, True]]

    def model_factory(data):
        seen.append(data)
        return None

    def optimize(acq, bounds, masks, **kwargs):
        assert kwargs["decision_time"] == 0.4
        assert kwargs["evaluation_time"] == 0.5
        assert kwargs["budget"].remaining == 2.0
        assert kwargs["output_costs"].tolist() == [[1.0, 2.0]]
        assert kwargs["fixed_features"] == {1: 0.5}
        return (
            bounds.new_tensor([[0.6, 0.5]]),
            masks[:1],
            bounds.new_tensor(0),
            bounds.new_tensor(1),
        )

    monkeypatch.setattr(decoupled, "optimize_temporal_decoupled", optimize)
    propose = create_decoupled_proposer(
        parameter_names=("x", "t"),
        output_names=("a", "b"),
        evaluation_masks=torch.tensor([[True, False]]),
        model_factory=model_factory,
        acquisition_factory=lambda model: Acquisition(),
        temporal=True,
        pending_fantasies=True,
        output_costs={"a": 1.0, "b": 2.0},
        total_budget=5.0,
    )
    study = create_study(
        search_space={"x": (0.0, 1.0), "t": (0.0, 1.0)},
        context_names=("t",),
        output_names=("a", "b"),
        decoupled_proposer=propose,
    )
    trial = study.add_trial(
        {"x": 0.5, "t": 0.2},
        evaluation_mask=("a", "b"),
        decision_time=0.1,
        evaluation_time=0.2,
    )
    study.start_trial(trial.number)
    study.tell(
        trial,
        observations={"a": 1.0, "b": 999.0},
        output_available_times={"a": 0.3, "b": 0.8},
    )
    candidate = study.ask(decision_time=0.4, evaluation_time=0.5, time_name="t")
    assert candidate.evaluation_mask == ("a",)
    assert candidate.evaluation_time == 0.5
    assert seen[0]["a"][1].tolist() == [[1.0]]
    assert seen[0]["b"][1].shape == (0, 1)


def test_timed_retry_reschedules_only_missing_outputs():
    study = create_study(
        search_space={"x": (0.0, 1.0), "t": (0.0, 10.0)},
        context_names=("t",),
        output_names=("a", "b"),
        decoupled_proposer=lambda *args, **kwargs: None,
    )
    trial = study.add_trial(
        {"x": 0.5, "t": 2.0},
        evaluation_mask=("a", "b"),
        decision_time=1.0,
        evaluation_time=2.0,
    )
    study.start_trial(trial.number)
    from robotorchan.study.trial import TrialState

    study.tell(
        trial,
        observations={"a": 1.0},
        output_available_times={"a": 3.0},
        state=TrialState.FAIL,
    )
    with pytest.raises(ValueError, match="valid new"):
        study.retry_failed(trial.number)
    retry = study.retry_failed(trial.number, decision_time=4.0, evaluation_time=5.0, time_name="t")
    assert retry.params == {"x": 0.5, "t": 5.0}
    assert retry.evaluation_mask == ("b",)
    assert retry.decision_time == 4.0
    assert retry.evaluation_time == 5.0
    assert study.get_trial(trial.number).observations == {"a": 1.0}


def test_real_temporal_decoupled_study_budget_and_resume():
    from botorch.models import ModelListGP, SingleTaskGP

    from robotorchan.acquisition import qDecoupledExpectedPredictiveInformationGain

    X = torch.tensor([[0.1, 0.1], [0.5, 0.2], [0.9, 0.3]], dtype=torch.double)
    masks = torch.tensor([[True, False], [False, True]])

    def model_factory(data):
        models = []
        for j, (train_X, train_Y) in enumerate(data.values()):
            model = SingleTaskGP(
                torch.cat([X, train_X]),
                torch.cat([X[:, :1].sin() + j, train_Y]),
            )
            model.eval()
            models.append(model)
        return ModelListGP(*models)

    def acquisition_factory(model):
        return qDecoupledExpectedPredictiveInformationGain(
            model=model,
            target_X=X.new_tensor([[0.2, 0.5], [0.8, 0.5]]),
            X_evaluation_mask=masks[:1],
            observation_noise=X.new_tensor([0.1, 0.1]),
        )

    proposer = create_decoupled_proposer(
        parameter_names=("x", "t"),
        output_names=("a", "b"),
        evaluation_masks=masks,
        model_factory=model_factory,
        acquisition_factory=acquisition_factory,
        optimizer_kwargs={"optimizer": "sobol", "optimizer_options": {"num_samples": 8}},
        temporal=True,
        output_costs={"a": 1.0, "b": 1.0},
        total_budget=2.0,
    )
    kwargs = {
        "search_space": {"x": (0.0, 1.0), "t": (0.0, 1.0)},
        "context_names": ("t",),
        "output_names": ("a", "b"),
        "decoupled_proposer": proposer,
    }
    study = create_study(**kwargs)
    first = study.ask(decision_time=0.3, evaluation_time=0.4, time_name="t")
    assert first.params["t"] == 0.4
    name = first.evaluation_mask[0]
    study.tell(first, observations={name: 0.5}, output_available_times={name: 0.4})
    restored = create_study(**kwargs, initial_trials=study.trials)
    second = restored.ask(decision_time=0.4, evaluation_time=0.5, time_name="t")
    assert second.params["t"] == 0.5
    name = second.evaluation_mask[0]
    restored.tell(second, observations={name: 0.6}, output_available_times={name: 0.5})
    with pytest.raises(ValueError, match="budget exhausted"):
        restored.ask(decision_time=0.5, evaluation_time=0.6, time_name="t")


def test_temporal_fidelity_budget_reconstructed_from_history(monkeypatch):
    from robotorchan.study import decoupled

    def optimize(acq, bounds, masks, **kwargs):
        assert kwargs["fidelity_dim"] == 2
        assert kwargs["fidelity_levels"].tolist() == [0.0, 1.0]
        assert kwargs["output_costs"].tolist() == [[1.0, 2.0], [3.0, 4.0]]
        assert kwargs["budget"].remaining == 3.0
        return (
            bounds.new_tensor([[0.5, 0.5, 0.0]]),
            masks[:1],
            bounds.new_tensor(0),
            bounds.new_tensor(1),
        )

    monkeypatch.setattr(decoupled, "optimize_temporal_decoupled", optimize)
    proposer = create_decoupled_proposer(
        parameter_names=("x", "t", "f"),
        output_names=("a", "b"),
        evaluation_masks=torch.tensor([[True, False]]),
        model_factory=lambda data: None,
        acquisition_factory=lambda model: None,
        temporal=True,
        allow_pending=True,
        fidelity_name="f",
        fidelity_costs={0.0: {"a": 1.0, "b": 2.0}, 1.0: {"a": 3.0, "b": 4.0}},
        total_budget=10.0,
    )
    kwargs = {
        "search_space": {"x": (0.0, 1.0), "t": (0.0, 1.0), "f": (0.0, 1.0)},
        "context_names": ("t",),
        "output_names": ("a", "b"),
        "decoupled_proposer": proposer,
    }
    study = create_study(**kwargs)
    trial = study.add_trial(
        {"x": 0.5, "t": 0.2, "f": 1.0},
        evaluation_mask=("a", "b"),
        decision_time=0.1,
        evaluation_time=0.2,
    )
    study.start_trial(trial.number)
    study.tell(trial, observations={"a": 1.0}, output_available_times={"a": 0.3})
    restored = create_study(**kwargs, initial_trials=study.trials)
    candidate = restored.ask(decision_time=0.4, evaluation_time=0.5, time_name="t")
    assert candidate.params["f"] == 0.0


def test_real_temporal_fidelity_study_budget_and_resume():
    from botorch.models import ModelListGP, SingleTaskGP

    from robotorchan.acquisition import qDecoupledExpectedPredictiveInformationGain

    X = torch.tensor(
        [[0.1, 0.1, 0.0], [0.5, 0.2, 1.0], [0.9, 0.3, 0.0]],
        dtype=torch.double,
    )
    masks = torch.tensor([[True, False], [False, True]])

    def model_factory(data):
        models = []
        for j, (train_X, train_Y) in enumerate(data.values()):
            model = SingleTaskGP(
                torch.cat([X, train_X]),
                torch.cat([X[:, :1].sin() + X[:, 2:] + j, train_Y]),
            )
            model.eval()
            models.append(model)
        return ModelListGP(*models)

    def acquisition_factory(model):
        return qDecoupledExpectedPredictiveInformationGain(
            model=model,
            target_X=X.new_tensor([[0.2, 0.5, 1.0], [0.8, 0.5, 1.0]]),
            X_evaluation_mask=masks[:1],
            observation_noise=X.new_tensor([0.1, 0.1]),
        )

    proposer = create_decoupled_proposer(
        parameter_names=("x", "t", "f"),
        output_names=("a", "b"),
        evaluation_masks=masks,
        model_factory=model_factory,
        acquisition_factory=acquisition_factory,
        optimizer_kwargs={"optimizer": "sobol", "optimizer_options": {"num_samples": 8}},
        temporal=True,
        allow_pending=True,
        fidelity_name="f",
        fidelity_costs={0.0: {"a": 1.0, "b": 1.0}, 1.0: {"a": 3.0, "b": 3.0}},
        total_budget=2.0,
    )
    kwargs = {
        "search_space": {"x": (0.0, 1.0), "t": (0.0, 1.0), "f": (0.0, 1.0)},
        "context_names": ("t",),
        "output_names": ("a", "b"),
        "decoupled_proposer": proposer,
    }
    study = create_study(**kwargs)
    first = study.ask(decision_time=0.3, evaluation_time=0.4, time_name="t")
    assert first.params["f"] == 0.0
    assert first.params["t"] == 0.4
    restored = create_study(**kwargs, initial_trials=study.trials)
    second = restored.ask(decision_time=0.4, evaluation_time=0.5, time_name="t")
    assert second.params["f"] == 0.0
    assert second.params["t"] == 0.5
    with pytest.raises(ValueError, match="budget exhausted"):
        restored.ask(decision_time=0.5, evaluation_time=0.6, time_name="t")
    name = first.evaluation_mask[0]
    restored.tell(first, observations={name: 0.5}, output_available_times={name: 0.6})
    with pytest.raises(ValueError, match="budget exhausted"):
        restored.ask(decision_time=0.6, evaluation_time=0.7, time_name="t")


@pytest.mark.parametrize("method", ["ucb", "ei"])
@pytest.mark.parametrize("q", [1, 2])
def test_named_dynamic_acquisition_builder_in_study(method, q):
    study = create_study(
        search_space={"x": (0.0, 1.0), "t": (0.0, 1.0)},
        context_names=("t",),
        model="make_dynamic_gp",
        acquisition="make_dynamic_acquisition",
        acquisition_kwargs={"method": method},
        optimizer="sobol",
        optimizer_kwargs={"raw_samples": 8},
        n_initial_trials=3,
        seed=17,
    )
    for i in range(3):
        t = i / 10
        trial = study.ask(decision_time=t, evaluation_time=t, time_name="t")
        study.tell(trial, trial.params["x"] + t, available_time=t)
    candidates = study.ask_batch(q, decision_time=0.4, evaluation_time=0.5, time_name="t")
    assert len(candidates) == q
    assert all(trial.params["t"] == 0.5 for trial in candidates)
