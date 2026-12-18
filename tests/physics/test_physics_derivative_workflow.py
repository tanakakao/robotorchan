"""Derivative observations in native Factory, BO, AL and Study workflows."""

import torch
from botorch.acquisition.fixed_feature import FixedFeatureAcquisitionFunction
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import ScaleKernel

from robotorchan.acquisition.active_learning.variance import qPosteriorVariance
from robotorchan.models import create_model
from robotorchan.optim.factory import create_optimizer
from robotorchan.physics import (
    DerivativeConstantMean,
    DerivativeObservationKernel,
    derivative_inputs,
)
from robotorchan.study import TrialState, create_study


def _build(train_X, train_Y):
    x_derivative = train_X.new_tensor([[0.25], [0.75]])
    y_derivative = -2 * (x_derivative - 0.6)
    x = torch.cat([derivative_inputs(train_X), derivative_inputs(x_derivative, 1)])
    y = torch.cat([train_Y, y_derivative])
    return create_model(
        "SingleTaskGP",
        train_X=x,
        train_Y=y,
        train_Yvar=torch.full_like(y, 1e-4),
        covar_module=ScaleKernel(DerivativeObservationKernel(1)),
        mean_module=DerivativeConstantMean(),
        outcome_transform=None,
    )


def _value_acquisition(model, best_f):
    acq = qLogExpectedImprovement(model, best_f=best_f)
    return FixedFeatureAcquisitionFunction(acq, d=2, columns=[1], values=[0.0])


def test_derivative_factory_bo_and_al():
    x = torch.tensor([[0.1], [0.4], [0.9]], dtype=torch.double)
    y = -(x - 0.6).square()
    model = _build(x, y)
    model.fit(optimizer_kwargs={"options": {"maxiter": 10}})
    bounds = x.new_tensor([[0.0], [1.0]])
    optimize = create_optimizer("botorch")
    acq = _value_acquisition(model, y.max().item())
    query = x[:2].unsqueeze(-2).clone().requires_grad_()
    score = acq(query)
    grad = torch.autograd.grad(score.sum(), query)[0]
    assert torch.isfinite(grad).all()
    candidate, value = optimize(acq, bounds, q=1, num_restarts=2, raw_samples=16)
    assert candidate.shape == (1, 1)
    assert torch.isfinite(value).all()
    assert ((candidate >= bounds[0]) & (candidate <= bounds[1])).all()
    for kind in (0, 1):
        variance = qPosteriorVariance(model)
        fixed = FixedFeatureAcquisitionFunction(variance, d=2, columns=[1], values=[kind])
        expected = model.posterior(derivative_inputs(query, kind)).variance.mean(dim=(-1, -2))
        torch.testing.assert_close(fixed(query), expected)
        grad = torch.autograd.grad(fixed(query).sum(), query)[0]
        assert torch.isfinite(grad).all()
        point, score = optimize(fixed, bounds, q=1, num_restarts=2, raw_samples=16)
        assert point.shape == (1, 1)
        assert torch.isfinite(score).all()


def test_derivative_conditioning_and_fantasize():
    x = torch.tensor([[0.1], [0.4], [0.9]], dtype=torch.double)
    model = _build(x, -(x - 0.6).square())
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    query = derivative_inputs(x[1:2], 1)
    before = model.posterior(query).variance
    y = -2 * (x[1:2] - 0.6)
    conditioned = model.condition_on_observations(X=query, Y=y, noise=torch.full_like(y, 1e-4))
    after = conditioned.posterior(query).variance
    assert (after <= before + 1e-8).all()
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([4]), seed=17)
    fantasy = model.fantasize(query, sampler=sampler)
    prediction = fantasy.posterior(derivative_inputs(x))
    assert prediction.mean.shape == (4, 3, 1)
    assert torch.isfinite(prediction.mean).all()


def test_derivative_native_study_with_auxiliary_sensitivities():
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        model=_build,
        acquisition=_value_acquisition,
        optimizer="sobol",
        optimizer_kwargs={"raw_samples": 16, "seed": 17},
        n_initial_trials=3,
        seed=17,
    )
    for _ in range(4):
        trial = study.ask()
        assert set(trial.params) == {"x"}
        study.tell(trial, -((trial.params["x"] - 0.6) ** 2))
    assert len(study.trials) == 4
    assert all(trial.state is TrialState.COMPLETE for trial in study.trials)
    assert study.best_value <= 0
