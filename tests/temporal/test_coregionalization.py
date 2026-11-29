"""LMC covariance and native long-format GP integration."""

import pytest
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import RBFKernel

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.temporal import asynchronous_task_rows, make_lmc_kernel, make_temporal_kernel


def test_lmc_matches_sum_of_native_coregionalization_components():
    X = torch.tensor([[0.1, 0], [0.4, 1], [0.8, 0]], dtype=torch.double)
    kernels = [
        make_temporal_kernel("matern", lengthscale=0.2).double(),
        make_temporal_kernel("periodic", period_length=0.5).double(),
    ]
    lmc = make_lmc_kernel(kernels, num_tasks=2, task_dim=1, ranks=[1, 2])
    K = lmc(X).to_dense()
    expected = torch.zeros_like(K)
    for term, kernel in zip(lmc.kernels, kernels, strict=True):
        task = term.kernels[1]
        B = task.covar_matrix.to_dense()
        ids = X[:, 1].long()
        expected = expected + kernel(X).to_dense() * B[ids[:, None], ids[None, :]]
    torch.testing.assert_close(K, expected)
    assert torch.linalg.eigvalsh(K).min() >= -1e-8
    K.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in lmc.parameters())
    with pytest.raises(ValueError, match="explicit"):
        make_lmc_kernel([RBFKernel()], num_tasks=2, task_dim=1)
    with pytest.raises(ValueError, match="exclude"):
        make_lmc_kernel([RBFKernel(active_dims=(1,))], num_tasks=2, task_dim=1)


def test_lmc_asynchronous_fit_joint_samples_and_fixed_task_q2():
    torch.manual_seed(82)
    t = torch.linspace(0, 1, 10, dtype=torch.double)[:, None]
    t0, t1 = t[::2], t[1::2]
    data = asynchronous_task_rows([t0, t1], [torch.sin(6 * t0) + t0, -torch.sin(6 * t1) + t1])
    kernel = make_lmc_kernel(
        [make_temporal_kernel("matern"), make_temporal_kernel("rbf")],
        num_tasks=2,
        task_dim=1,
    ).double()
    model = SingleTaskGP(data.X, data.Y, covar_module=kernel)
    model.fit(optimizer_kwargs={"options": {"maxiter": 8}})
    query = t.new_tensor([[1.1, 0], [1.1, 1], [1.3, 0], [1.3, 1]])
    p = model.posterior(query)
    assert p.mean.shape == (4, 1)
    assert p.rsample(torch.Size([4])).shape == (4, 4, 1)
    assert p.distribution.covariance_matrix.shape == (4, 4)
    acq = qLogExpectedImprovement(
        model,
        best_f=data.Y[data.tasks == 0].max(),
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=82),
    )
    candidate, score = optimize_acqf(
        acq,
        t.new_tensor([[1.01, 0], [1.4, 1]]),
        q=2,
        num_restarts=2,
        raw_samples=8,
        fixed_features={1: 0.0},
        options={"maxiter": 10},
    )
    assert candidate.shape == (2, 2)
    assert (candidate[:, 1] == 0).all()
    assert torch.isfinite(score)
