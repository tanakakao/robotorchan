"""Physics-informed optimization through the existing scalar Study lifecycle."""

import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from torch import nn

from robotorchan.acquisition import (
    make_colabo_acquisition,
    make_pibo_acquisition,
    qJointExpectedPredictiveInformationGain,
    qStraddle,
)
from robotorchan.models import SingleTaskGP
from robotorchan.physics import PhysicsMean
from robotorchan.study import create_study


def physical(x):
    return -(x[..., 0] - 0.7).square()


class LocationPrior(nn.Module):
    def forward(self, x):
        return -4 * (x[..., 0] - 0.7).square()


@pytest.mark.parametrize("method", ["physical", "pibo", "colabo"])
def test_physics_study_ask_tell_resume(method):
    seen = []

    def model_builder(X, Y):
        seen.append(Y.detach().clone())
        return SingleTaskGP(
            X,
            Y,
            train_Yvar=torch.full_like(Y, 0.01),
            mean_module=PhysicsMean(physical) if method == "physical" else None,
            outcome_transform=None,
        )

    def acquisition(model, best_f):
        if method == "colabo":
            return make_colabo_acquisition(
                model,
                model.train_inputs[0].new_tensor([[0.0], [1.0]]),
                best_f=best_f,
                num_samples=4,
                raw_samples=8,
                num_restarts=2,
                location_log_prior=LocationPrior(),
            )
        base = LogExpectedImprovement(model, best_f=best_f)
        if method == "pibo":
            return make_pibo_acquisition(
                base, LocationPrior(), iteration=len(seen[-1]) - 2, log=True
            )
        return base

    kwargs = dict(
        search_space={"x": (0.0, 1.0)},
        model=model_builder,
        acquisition=acquisition,
        n_initial_trials=3,
        optimizer="sobol",
        optimizer_kwargs={"optimizer_options": {"num_samples": 8}},
        seed=7,
    )
    study = create_study(**kwargs)
    for _ in range(4):
        trial = study.ask()
        assert 0 <= trial.params["x"] <= 1
        study.tell(trial, -((trial.params["x"] - 0.65) ** 2))
    assert len(seen) == 1 and len(seen[0]) == 3
    restored = create_study(**kwargs, initial_trials=study.trials)
    trial = restored.ask()
    assert trial.number == 4
    assert 0 <= trial.params["x"] <= 1
    restored.tell(trial, -((trial.params["x"] - 0.65) ** 2))
    assert len(seen) == 2 and len(seen[-1]) == 4


def test_dynamic_physics_study_uses_arrived_observations():
    from robotorchan.models.temporal.dynamic import make_dynamic_gp

    seen = []

    def law(z):
        return -(z[..., 0] - 0.2 - 0.6 * z[..., 1]).square()

    def builder(X, Y, *, decision_time, time_dim, available_times):
        seen.append((X.clone(), Y.clone(), available_times.clone()))
        return make_dynamic_gp(
            X,
            Y,
            decision_time=decision_time,
            time_dim=time_dim,
            available_times=available_times,
            train_Yvar=torch.full_like(Y, 0.01),
            mean_module=PhysicsMean(law),
            outcome_transform=None,
        )

    kwargs = dict(
        search_space={"x": (0.0, 1.0), "t": (0.0, 1.0)},
        context_names=("t",),
        model=builder,
        n_initial_trials=3,
        seed=11,
        optimizer="sobol",
        optimizer_kwargs={"optimizer_options": {"num_samples": 8}},
    )
    study = create_study(**kwargs)
    for i in range(4):
        t = i / 10
        trial = study.ask(decision_time=t, evaluation_time=t, time_name="t")
        study.tell(trial, float(i), available_time=0.9 if i == 1 else t)
    restored = create_study(**kwargs, initial_trials=study.trials)
    candidate = restored.ask(decision_time=0.4, evaluation_time=0.5, time_name="t")
    assert candidate.params["t"] == 0.5
    assert 0 <= candidate.params["x"] <= 1
    assert len(seen) == 1
    X, Y, arrivals = seen[0]
    torch.testing.assert_close(Y[:, 0], Y.new_tensor([0.0, 2.0, 3.0]))
    assert (X[:, 1] <= 0.4).all()
    assert (arrivals <= 0.4).all()
    restored.tell(candidate, 0.0, available_time=0.6)
    assert restored.get_trial(candidate.number).available_time == 0.6


@pytest.mark.parametrize("method", ["field", "boundary"])
def test_physics_active_learning_study_ask_tell_resume(method):
    seen = []

    def law(x):
        return x[..., 0] - 0.65

    def builder(X, Y):
        seen.append((X.clone(), Y.clone()))
        return SingleTaskGP(
            X,
            Y,
            train_Yvar=torch.full_like(Y, 0.01),
            mean_module=PhysicsMean(law),
            outcome_transform=None,
        )

    def acquisition(model):
        if method == "boundary":
            return qStraddle(model, target=0.0)
        target = torch.linspace(0, 1, 9, dtype=model.train_inputs[0].dtype)[:, None]
        return qJointExpectedPredictiveInformationGain(model, target, observation_noise=0.01)

    kwargs = dict(
        search_space={"x": (0.0, 1.0)},
        model=builder,
        acquisition=acquisition,
        n_initial_trials=3,
        optimizer="sobol",
        optimizer_kwargs={"optimizer_options": {"num_samples": 16}},
        seed=21,
    )
    study = create_study(**kwargs)
    for _ in range(3):
        trial = study.ask()
        study.tell(trial, trial.params["x"] - 0.6)
    batch = study.ask_batch(2)
    for trial in batch:
        assert 0 <= trial.params["x"] <= 1
        study.tell(trial, trial.params["x"] - 0.6)
    assert len(seen) == 1
    assert len(seen[0][0]) == 3
    restored = create_study(**kwargs, initial_trials=study.trials)
    candidate = restored.ask()
    assert candidate.number == 5
    assert len(seen[-1][0]) == 5
    torch.testing.assert_close(seen[-1][1], seen[-1][0] - 0.6)
    restored.tell(candidate, candidate.params["x"] - 0.6)
