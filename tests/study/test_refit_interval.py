"""Refit interval validation and exact GP conditioning."""

import pytest
import torch

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.study import create_study


def test_refit_interval(monkeypatch):
    calls = []

    def fit(model):
        calls.append(1)
        model.eval()

    monkeypatch.setattr(SingleTaskGP, "fit", fit)
    study = create_study(search_space={"x": (0.0, 1.0)}, n_initial_trials=20, refit_interval=3)
    generator = study._generator
    for _ in range(2):
        trial = study.ask()
        study.tell(trial, trial.params["x"])
    generator.fit_model(list(study.trials))
    trial = study.ask()
    study.tell(trial, trial.params["x"])
    model, x, y = generator.fit_model(list(study.trials))
    assert len(calls) == 1
    assert len(x) == len(y) == 3
    assert model.train_inputs[0].shape[-2] == 3
    assert torch.isfinite(model.posterior(x).mean).all()
    generator.fit_model(list(study.trials), force_refit=True)
    assert len(calls) == 2


@pytest.mark.parametrize("interval", [0, -1, True, 1.5])
def test_invalid_interval(interval):
    with pytest.raises(ValueError, match="refit_interval"):
        create_study(search_space={"x": (0.0, 1.0)}, refit_interval=interval)
