"""Native operator GP decision and variational sign-observation workflows."""

import torch
from botorch.acquisition import AcquisitionFunction
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import ScaleKernel
from gpytorch.means import ZeroMean

from robotorchan.acquisition.active_learning.variance import qPosteriorVariance
from robotorchan.models import create_model
from robotorchan.optim.factory import create_optimizer
from robotorchan.physics import (
    DirectionalDerivativeRBFKernel,
    LinearOperatorKernel,
    local_operator_inputs,
    probit_expected_log_likelihood,
)
from robotorchan.study import TrialState, create_study


def _kernel():
    return ScaleKernel(
        LinearOperatorKernel(DirectionalDerivativeRBFKernel(1), terms=3, feature_dim=4)
    )


def _values(x):
    return local_operator_inputs(x, value=1.0)


class _SpatialAcquisition(AcquisitionFunction):
    """Map design coordinates to operator rows before invoking a native acquisition."""

    def __init__(self, acquisition, derivative=False):
        super().__init__(model=acquisition.model)
        self.acquisition = acquisition
        self.derivative = derivative

    def forward(self, x):
        if self.derivative:
            rows = local_operator_inputs(x, gradient=x.new_ones(1))
        else:
            rows = _values(x)
        return self.acquisition(rows)


def _build(train_X, train_Y):
    collocation = train_X.new_tensor([[0.25], [0.75]])
    residual = local_operator_inputs(collocation, hessian=train_X.new_tensor([[1.0]]))
    x = torch.cat([_values(train_X), residual])
    y = torch.cat([train_Y, train_Y.new_full((2, 1), -2.0)])
    return create_model(
        "SingleTaskGP",
        train_X=x,
        train_Y=y,
        train_Yvar=torch.full_like(y, 1e-4),
        covar_module=_kernel(),
        mean_module=ZeroMean(),
        outcome_transform=None,
    )


def _acquisition(model, best_f):
    return _SpatialAcquisition(qLogExpectedImprovement(model, best_f=best_f))


def test_operator_factory_bo_al_and_fantasy():
    x = torch.tensor([[0.1], [0.4], [0.9]], dtype=torch.double)
    y = -(x - 0.6).square()
    model = _build(x, y)
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    bounds = x.new_tensor([[0.0], [1.0]])
    optimize = create_optimizer("botorch")
    query = x[:2].unsqueeze(-2).clone().requires_grad_()
    for acq in (
        _acquisition(model, y.max().item()),
        _SpatialAcquisition(qPosteriorVariance(model), derivative=True),
    ):
        score = acq(query)
        grad = torch.autograd.grad(score.sum(), query)[0]
        assert torch.isfinite(grad).all()
        candidate, score = optimize(acq, bounds, q=1, num_restarts=2, raw_samples=16)
        assert candidate.shape == (1, 1)
        assert torch.isfinite(score).all()
    residual = local_operator_inputs(x[:1], gradient=x.new_ones(1))
    before = model.posterior(residual).variance
    target = -2 * (x[:1] - 0.6)
    updated = model.condition_on_observations(
        X=residual, Y=target, noise=torch.full_like(target, 1e-4)
    )
    assert (updated.posterior(residual).variance <= before + 1e-8).all()
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([4]), seed=17)
    fantasy = model.fantasize(residual, sampler=sampler)
    assert fantasy.posterior(_values(x)).mean.shape == (4, 3, 1)


def test_operator_native_study():
    study = create_study(
        search_space={"x": (0.0, 1.0)},
        model=_build,
        acquisition=_acquisition,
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


def test_operator_variational_mixed_observation_elbo():
    torch.manual_seed(17)
    x = torch.linspace(0.1, 0.9, 5, dtype=torch.double).unsqueeze(-1)
    y = x.square()
    values = _values(x)
    signs = local_operator_inputs(x, gradient=x.new_ones(1))
    model = create_model(
        "SingleTaskVariationalGP",
        train_X=values,
        train_Y=y,
        covar_module=_kernel(),
        mean_module=ZeroMean(),
        inducing_points=values.clone(),
        learn_inducing_points=False,
        outcome_transform=None,
    )
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    rng = torch.Generator().manual_seed(19)
    noise = torch.randn(64, len(x), dtype=x.dtype, generator=rng)

    def loss():
        observed = model.model(values)
        constrained = model.model(signs)
        log_y = model.likelihood.expected_log_prob(y.squeeze(-1), observed).sum()
        log_s = probit_expected_log_likelihood(
            constrained.mean,
            constrained.variance,
            torch.zeros_like(constrained.mean),
            softness=0.5,
            samples=noise,
        ).sum()
        kl = model.model.variational_strategy.kl_divergence().sum()
        return -(log_y + log_s - kl) / (2 * len(x))

    initial = loss().detach()
    for _ in range(30):
        optimizer.zero_grad()
        objective = loss()
        objective.backward()
        optimizer.step()
    assert loss().detach() < initial
    model.eval()
    model.likelihood.eval()
    with torch.no_grad():
        posterior = model.posterior(values)
        derivative = model.posterior(signs)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(derivative.variance).all()
    inducing = model.model.variational_strategy.inducing_points
    torch.testing.assert_close(inducing, values)
    assert not inducing.requires_grad
