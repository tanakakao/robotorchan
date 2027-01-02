import pytest
import torch

from robotorchan.study import Categorical, Continuous, TrialState, create_study


class Recorder:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def fit(self):
        self.draw = torch.rand(1)


def acquisition(model, best_f, X_baseline):
    return model, best_f, X_baseline, torch.rand(1)


@pytest.mark.parametrize(("direction", "sign"), [("maximize", 1), ("minimize", -1)])
def test_current_snapshot(direction, sign):
    study = create_study(
        search_space={"x": Continuous(0, 1)},
        direction=direction,
        model=Recorder,
        acquisition=acquisition,
        n_initial_trials=6,
        seed=17,
    )
    with pytest.raises(ValueError, match="completed trial"):
        study.fit()
    study.optimize(lambda trial: trial.number + 1.0, max_evaluations=2)
    history = study.trials
    state = torch.get_rng_state()
    assert study.fit() is study
    model = study.model
    acq = study.acquisition
    assert acq[0] is model
    assert acq[1] == max(sign, 2 * sign)
    assert torch.equal(acq[2], model.x)
    assert model.y.tolist() == [[sign], [2 * sign]]
    assert torch.equal(state, torch.get_rng_state())
    assert study.trials == history
    study.tell(study.ask(), state=TrialState.FAIL)
    assert study.fit().model is model
    pending = study.ask()
    assert study.acquisition is acq
    study.tell(pending, 3.0)
    assert not study.is_fitted
    assert study.acquisition is not acq
    assert study.model.y.tolist()[-1] == [3 * sign]
    latest = study.model
    assert study.fit(force=True).model is not latest


def test_mixed_inspection():
    study = create_study(
        search_space={"x": Continuous(0, 1), "cat": Categorical([0, 1, 2])},
        n_initial_trials=6,
        seed=17,
    )
    study.optimize(lambda t: t.params["x"] + t.params["cat"], max_evaluations=6)
    probe = torch.tensor([[0.5, 1.0]], dtype=torch.double)
    assert torch.isfinite(study.model.posterior(probe).mean).all()
    assert study.acquisition.model is study.model
    assert len(study.trials) == 6


def test_unsupported_histories():
    study = create_study(
        search_space={"x": Continuous(0, 1)},
        output_names=("response",),
        decoupled_proposer=lambda: None,
    )
    with pytest.raises(NotImplementedError, match="scalar"):
        study.fit()
    timed = create_study(
        search_space={"x": Continuous(0, 1), "time": Continuous(0, 10)},
        context_names=("time",),
    )
    trial = timed.ask(decision_time=1, evaluation_time=2, time_name="time")
    timed.tell(trial, 0.5, available_time=3)
    with pytest.raises(NotImplementedError, match="clock"):
        timed.fit()
