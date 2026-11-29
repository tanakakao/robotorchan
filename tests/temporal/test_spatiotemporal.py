"""Native multitask and spatiotemporal covariance integration."""

import pytest
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.objective import ScalarizedPosteriorTransform
from botorch.optim import optimize_acqf

from robotorchan.models.standard.multitask import KroneckerMultiTaskGP, MultiTaskGP
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal import (
    asynchronous_task_rows,
    make_spatiotemporal_kernel,
    make_temporal_kernel,
    temporal_task_rows,
)


def test_long_format_provenance_and_noise():
    X = torch.arange(3, dtype=torch.double)[:, None]
    Y = X.new_tensor([[1, float("nan")], [2, 3], [float("nan"), 4]])
    noise = X.new_tensor([[0.1, float("nan")], [0.2, 0.3], [float("nan"), 0.4]])
    data = temporal_task_rows(X, Y, Yvar=noise)
    torch.testing.assert_close(data.X, X.new_tensor([[0, 0], [1, 0], [1, 1], [2, 1]]))
    torch.testing.assert_close(data.Y, Y[data.rows, data.tasks].unsqueeze(-1))
    torch.testing.assert_close(data.Yvar, noise[data.rows, data.tasks].unsqueeze(-1))
    async_data = asynchronous_task_rows(
        [X[:2], X[1:]], [Y[:2, :1], Y[1:, 1:]], Yvar_by_task=[noise[:2, :1], noise[1:, 1:]]
    )
    torch.testing.assert_close(async_data.Y[:, 0], X.new_tensor([1, 2, 3, 4]))
    assert async_data.rows.tolist() == [0, 1, 0, 1]
    assert async_data.tasks.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize("composition", ["product", "sum", "sum_product"])
def test_space_time_covariance_psd_and_gradient(composition):
    X = torch.rand(9, 3, dtype=torch.double, generator=torch.Generator().manual_seed(80))
    X.requires_grad_()
    k = make_spatiotemporal_kernel(time_dim=2, spatial_dims=(0, 1), composition=composition)
    k = k.double()
    K = k(X).to_dense()
    torch.testing.assert_close(K, K.T)
    assert torch.linalg.eigvalsh(K).min() >= -1e-8
    assert torch.isfinite(torch.autograd.grad(K.sum(), X)[0]).all()
    with pytest.raises(ValueError, match="distinct"):
        make_spatiotemporal_kernel(time_dim=0, spatial_dims=(0, 1))


def test_asynchronous_icm_fit_and_candidate():
    t = torch.linspace(0, 1, 9, dtype=torch.double)[:, None]
    t0, t1 = t[::2], t[1::2]
    data = asynchronous_task_rows([t0, t1], [torch.sin(5 * t0), 0.8 * torch.sin(5 * t1)])
    model = MultiTaskGP(
        data.X,
        data.Y,
        task_feature=1,
        covar_module=make_temporal_kernel("matern").double(),
        rank=1,
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 8}})
    query = t.new_tensor([[1.1], [1.3]])
    p = model.posterior(query)
    assert p.mean.shape == (2, 2)
    assert p.rsample(torch.Size([3])).shape == (3, 2, 2)
    transform = ScalarizedPosteriorTransform(weights=t.new_tensor([0.7, 0.3]))
    acq = LogExpectedImprovement(model, best_f=0.5, posterior_transform=transform)
    candidate, score = optimize_acqf(
        acq, t.new_tensor([[1.01], [1.4]]), q=1, num_restarts=2, raw_samples=8
    )
    assert candidate.shape == (1, 1)
    assert torch.isfinite(score)


def test_block_kronecker_and_space_time_gp():
    X = torch.rand(8, 2, dtype=torch.double, generator=torch.Generator().manual_seed(81))
    y = torch.sin(4 * X[:, :1]) + X[:, 1:]
    k = make_spatiotemporal_kernel(time_dim=0, spatial_dims=(1,)).double()
    model = KroneckerMultiTaskGP(X, torch.cat((y, 0.7 * y), dim=-1), data_covar_module=k)
    model.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    p = model.posterior(X[:2])
    assert p.mean.shape == (2, 2)
    assert torch.isfinite(p.rsample(torch.Size([3]))).all()
    gp = SingleTaskGP(
        X, y, covar_module=make_spatiotemporal_kernel(time_dim=0, spatial_dims=(1,)).double()
    )
    gp.fit(optimizer_kwargs={"options": {"maxiter": 5}})
    assert gp.posterior(X[:2]).mean.shape == (2, 1)
