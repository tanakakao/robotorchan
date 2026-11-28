"""Tests for infinite-width neural-network kernel GP models."""

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.optim import optimize_acqf, optimize_acqf_mixed
from gpytorch.mlls import ExactMarginalLogLikelihood

from robotorchan.models import (
    InfiniteWidthBNNGP,
    InfiniteWidthBNNKroneckerMultiTaskGP,
    InfiniteWidthBNNMultiTaskGP,
    MixedInfiniteWidthBNNGP,
    MixedInfiniteWidthBNNKroneckerMultiTaskGP,
)
from robotorchan.models.expressive.infinite_width_bnn import InfiniteWidthReLUKernel


def _data() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(31)
    X = torch.rand(12, 3, dtype=torch.double)
    Y = torch.sin(5.0 * X[:, :1]) + X[:, 1:2] * X[:, 2:3]
    return X, Y


def test_infinite_width_relu_kernel_is_symmetric_and_finite() -> None:
    X, _ = _data()
    kernel = InfiniteWidthReLUKernel(depth=3, ard_num_dims=3).to(X)

    covariance = kernel(X, X).to_dense()

    assert covariance.shape == (12, 12)
    assert torch.allclose(covariance, covariance.transpose(-1, -2), atol=1e-10)
    assert torch.isfinite(covariance).all()
    assert torch.all(covariance.diagonal() > 0)
    eigenvalues = torch.linalg.eigvalsh(covariance)
    assert eigenvalues.min() >= -1e-8


def test_infinite_width_bnn_gp_uses_common_exact_gp_contract() -> None:
    X, Y = _data()
    model = InfiniteWidthBNNGP(X, Y, depth=2)

    assert torch.equal(model.raw_train_X, X)
    assert torch.equal(model.raw_train_Y, Y)
    assert isinstance(model.make_mll(), ExactMarginalLogLikelihood)
    assert model.depth == 2


def test_infinite_width_bnn_gp_posterior_and_qlogei_are_finite() -> None:
    X, Y = _data()
    model = InfiniteWidthBNNGP(X, Y, depth=2)
    model.eval()

    posterior = model.posterior(X[:3])
    objective = GenericMCObjective(lambda samples, X=None: samples.squeeze(-1))
    acquisition = qLogExpectedImprovement(model=model, best_f=Y.max(), objective=objective)
    value = acquisition(X[:2].unsqueeze(0))

    assert posterior.mean.shape == (3, 1)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
    assert torch.isfinite(value).all()


def test_infinite_width_bnn_gp_optimize_acqf_runs() -> None:
    X, Y = _data()
    model = InfiniteWidthBNNGP(X, Y, depth=2)
    model.eval()
    acquisition = qLogExpectedImprovement(model=model, best_f=Y.max())
    bounds = torch.stack((torch.zeros(3, dtype=X.dtype), torch.ones(3, dtype=X.dtype)))

    candidate, value = optimize_acqf(
        acquisition,
        bounds=bounds,
        q=1,
        num_restarts=2,
        raw_samples=12,
        options={"maxiter": 12},
    )

    assert candidate.shape == (1, 3)
    assert torch.isfinite(candidate).all()
    assert torch.isfinite(value).all()


def test_infinite_width_bnn_kernel_validates_hyperparameters() -> None:
    for kwargs in (
        {"depth": 0},
        {"weight_variance": 0.0},
        {"bias_variance": -0.1},
        {"eps": 0.0},
    ):
        try:
            InfiniteWidthReLUKernel(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for {kwargs}.")


def _multitask_data() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(37)
    data_X = torch.rand(12, 2, dtype=torch.double)
    tasks = torch.arange(12, dtype=torch.double).remainder(3).unsqueeze(-1)
    train_X = torch.cat((data_X[:, :1], tasks, data_X[:, 1:]), dim=-1)
    train_Y = torch.sin(4.0 * data_X[:, :1]) + 0.3 * data_X[:, 1:] + 0.2 * tasks
    return train_X, train_Y


def test_infinite_width_bnn_multitask_uses_common_contract() -> None:
    X, Y = _multitask_data()
    model = InfiniteWidthBNNMultiTaskGP(X, Y, task_feature=1, depth=2)

    torch.testing.assert_close(model.raw_train_X, X)
    torch.testing.assert_close(model.raw_train_Y, Y)
    assert isinstance(model.make_mll(), ExactMarginalLogLikelihood)
    assert model.depth == 2
    data_kernel = model.covar_module.kernels[0]
    assert data_kernel.base_kernel.active_dims.tolist() == [0, 2]


def test_infinite_width_bnn_multitask_posterior_is_finite() -> None:
    X, Y = _multitask_data()
    model = InfiniteWidthBNNMultiTaskGP(X, Y, task_feature=1, depth=2)
    model.eval()

    posterior = model.posterior(X[:4])

    assert posterior.mean.shape == (4, 1)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()


def test_infinite_width_bnn_multitask_qlogei_runs() -> None:
    X, Y = _multitask_data()
    model = InfiniteWidthBNNMultiTaskGP(X, Y, task_feature=1, depth=2)
    model.eval()
    objective = GenericMCObjective(lambda samples, X=None: samples.squeeze(-1))
    acquisition = qLogExpectedImprovement(
        model=model,
        best_f=Y.max(),
        objective=objective,
    )

    value = acquisition(X[:2].unsqueeze(0))

    assert torch.isfinite(value).all()


def test_mixed_infinite_width_bnn_supports_posterior() -> None:
    X = torch.tensor([[0.0, 0.0], [0.2, 1.0], [0.6, 0.0], [1.0, 1.0]], dtype=torch.double)
    Y = (X[:, :1] + 0.4 * X[:, 1:2]).sin()
    model = MixedInfiniteWidthBNNGP(X, Y, cat_dims=[1], depth=2)
    model.eval()

    posterior = model.posterior(X[:2])

    assert model.cat_dims == (1,)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()


def _kronecker_data() -> tuple[torch.Tensor, torch.Tensor]:
    X = torch.linspace(0.1, 0.9, 8, dtype=torch.double).unsqueeze(-1)
    Y = torch.cat((torch.sin(4.0 * X), torch.cos(3.0 * X)), dim=-1)
    return X, Y


def test_infinite_width_bnn_kronecker_contract_and_hyperparameters() -> None:
    X, Y = _kronecker_data()
    model = InfiniteWidthBNNKroneckerMultiTaskGP(
        X, Y, depth=3, weight_variance=1.4, bias_variance=0.2, ard=True
    )

    torch.testing.assert_close(model.raw_train_X, X)
    torch.testing.assert_close(model.raw_train_Y, Y)
    assert isinstance(model.make_mll(), ExactMarginalLogLikelihood)
    assert model.depth == 3
    assert model.weight_variance == 1.4
    assert model.bias_variance == 0.2
    data_kernel = model.covar_module.data_covar_module.base_kernel
    assert isinstance(data_kernel, InfiniteWidthReLUKernel)
    assert data_kernel.ard_num_dims == 1


def test_infinite_width_bnn_kronecker_posterior_sampling_and_qlogei() -> None:
    X, Y = _kronecker_data()
    model = InfiniteWidthBNNKroneckerMultiTaskGP(X, Y, depth=2)
    model.eval()
    model.likelihood.eval()

    posterior = model.posterior(X[:3])
    samples = posterior.rsample(torch.Size([4]))
    objective = GenericMCObjective(lambda values, X=None: values.mean(dim=-1))
    acquisition = qLogExpectedImprovement(
        model=model, best_f=Y.mean(dim=-1).max(), objective=objective
    )
    value = acquisition(X[:2].unsqueeze(0))

    assert posterior.mean.shape == (3, 2)
    assert samples.shape == (4, 3, 2)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
    assert torch.isfinite(samples).all()
    assert torch.isfinite(value).all()


def test_infinite_width_bnn_kronecker_optimize_acqf_runs() -> None:
    X, Y = _kronecker_data()
    model = InfiniteWidthBNNKroneckerMultiTaskGP(X, Y, depth=2)
    model.eval()
    model.likelihood.eval()
    objective = GenericMCObjective(lambda values, X=None: values.mean(dim=-1))
    acquisition = qLogExpectedImprovement(
        model=model, best_f=Y.mean(dim=-1).max(), objective=objective
    )
    bounds = torch.tensor([[0.2], [0.8]], dtype=torch.double)

    candidate, value = optimize_acqf(
        acquisition,
        bounds=bounds,
        q=1,
        num_restarts=2,
        raw_samples=12,
        options={"maxiter": 12},
    )

    assert candidate.shape == (1, 1)
    assert torch.isfinite(candidate).all()
    assert torch.isfinite(value).all()


def _mixed_kronecker_data() -> tuple[torch.Tensor, torch.Tensor]:
    X = torch.tensor(
        [[0.15, 0.0], [0.30, 1.0], [0.45, 0.0], [0.60, 1.0], [0.75, 0.0], [0.85, 1.0]],
        dtype=torch.double,
    )
    Y = torch.stack((torch.sin(4.0 * X[:, 0]), torch.cos(3.0 * X[:, 0])), dim=-1)
    return X, Y


def test_mixed_infinite_width_bnn_kronecker_contract_and_negative_cat_dims() -> None:
    X, Y = _mixed_kronecker_data()
    model = MixedInfiniteWidthBNNKroneckerMultiTaskGP(X, Y, cat_dims=[-1], depth=3)

    torch.testing.assert_close(model.raw_train_X, X)
    torch.testing.assert_close(model.raw_train_Y, Y)
    assert model.cat_dims == (1,)
    assert model.depth == 3
    assert isinstance(model.make_mll(), ExactMarginalLogLikelihood)


def test_mixed_infinite_width_bnn_kronecker_posterior_and_sampling_are_finite() -> None:
    X, Y = _mixed_kronecker_data()
    model = MixedInfiniteWidthBNNKroneckerMultiTaskGP(X, Y, cat_dims=[1])
    model.eval()
    model.likelihood.eval()

    posterior = model.posterior(X[:3])
    samples = posterior.rsample(torch.Size([4]))

    assert posterior.mean.shape == (3, 2)
    assert samples.shape == (4, 3, 2)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()
    assert torch.isfinite(samples).all()


def test_mixed_infinite_width_bnn_kronecker_categorical_path_changes_covariance() -> None:
    X, Y = _mixed_kronecker_data()
    model = MixedInfiniteWidthBNNKroneckerMultiTaskGP(X, Y, cat_dims=[1])
    kernel = model.covar_module.data_covar_module
    same = torch.tensor([[0.4, 0.0], [0.4, 0.0]], dtype=torch.double)
    changed = torch.tensor([[0.4, 0.0], [0.4, 1.0]], dtype=torch.double)

    same_covariance = kernel(same, same).to_dense()[0, 1]
    changed_covariance = kernel(changed, changed).to_dense()[0, 1]

    assert not torch.allclose(same_covariance, changed_covariance)


def test_mixed_infinite_width_bnn_kronecker_qlogei_and_mixed_optimizer_run() -> None:
    X, Y = _mixed_kronecker_data()
    model = MixedInfiniteWidthBNNKroneckerMultiTaskGP(X, Y, cat_dims=[1])
    model.eval()
    model.likelihood.eval()
    objective = GenericMCObjective(lambda values, X=None: values.mean(dim=-1))
    acquisition = qLogExpectedImprovement(
        model=model, best_f=Y.mean(dim=-1).max(), objective=objective
    )
    bounds = torch.tensor([[0.2, 0.0], [0.8, 1.0]], dtype=torch.double)

    candidate, value = optimize_acqf_mixed(
        acquisition,
        bounds=bounds,
        q=1,
        num_restarts=2,
        raw_samples=12,
        fixed_features_list=[{1: 0.0}, {1: 1.0}],
        options={"maxiter": 12},
    )

    assert candidate.shape == (1, 2)
    assert candidate[0, 1].item() in {0.0, 1.0}
    assert torch.isfinite(candidate).all()
    assert torch.isfinite(value).all()


def test_relu_kernel_endpoint_gradients_and_diagonal() -> None:
    X = torch.tensor([[0.0, 0.0], [0.4, 0.7], [-0.4, -0.7], [0.4, 0.7]], dtype=torch.double)
    X.requires_grad_()
    kernel = InfiniteWidthReLUKernel(depth=2, bias_variance=0.0, ard_num_dims=2).to(X)
    covariance = kernel(X, X).to_dense()
    expected = (X / kernel.lengthscale).square().mean(-1) / 4
    torch.testing.assert_close(covariance.diagonal(), expected)
    torch.testing.assert_close(kernel(X, X, diag=True), expected)
    covariance.sum().backward()
    assert torch.isfinite(X.grad).all()
    assert torch.isfinite(kernel.raw_lengthscale.grad).all()


def test_ibnn_exact_mll_gradient_and_fit() -> None:
    torch.manual_seed(0)
    X = torch.rand(12, 2, dtype=torch.double)
    Y = torch.sin(2 * torch.pi * X[:, :1]) + 0.2 * X[:, 1:2]
    model = InfiniteWidthBNNGP(X, Y, depth=2)
    model.train()
    mll = model.make_mll()
    loss = -mll(model(*model.train_inputs), model.train_targets)
    loss.backward()
    kernel = model.covar_module.base_kernel
    assert torch.isfinite(kernel.raw_lengthscale.grad).all()
    model.zero_grad()
    model.fit()
    with torch.no_grad():
        posterior = model.posterior(X)
        assert torch.isfinite(posterior.mean).all()
        assert torch.isfinite(posterior.variance).all()
