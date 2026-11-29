"""Full joint multi-output posterior and native multiobjective acquisition."""

import torch
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning

from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal import LongFormatMultiOutputGP
from robotorchan.temporal import make_lmc_kernel, make_temporal_kernel, temporal_task_rows


def test_lmc_multioutput_joint_posterior_and_q2_hypervolume():
    torch.manual_seed(84)
    t = torch.linspace(0, 1, 7, dtype=torch.double)[:, None]
    Y = torch.cat((torch.sin(4 * t), torch.cos(4 * t)), dim=-1)
    data = temporal_task_rows(t, Y)
    kernel = make_lmc_kernel(
        [make_temporal_kernel("matern"), make_temporal_kernel("rbf")],
        num_tasks=2,
        task_dim=1,
    ).double()
    scalar = SingleTaskGP(data.X, data.Y, covar_module=kernel)
    scalar.fit(optimizer_kwargs={"options": {"maxiter": 8}})
    model = LongFormatMultiOutputGP(scalar, t.new_tensor([0, 1]))
    X = t.new_tensor([[[0.3], [0.7]], [[0.4], [0.8]]]).requires_grad_()
    p = model.posterior(X)
    ids = t.new_tensor([0, 1]).view(1, 1, 2, 1).expand(2, 2, 2, 1)
    long_X = torch.cat((X.unsqueeze(-2).expand(2, 2, 2, 1), ids), dim=-1).reshape(2, 4, 2)
    ref = scalar.posterior(long_X)
    torch.testing.assert_close(p.mean.reshape(2, 4, 1), ref.mean)
    torch.testing.assert_close(p.distribution.covariance_matrix, ref.distribution.covariance_matrix)
    assert p.rsample(torch.Size([3])).shape == (3, 2, 2, 2)
    subset = model.posterior(X, output_indices=[1])
    torch.testing.assert_close(subset.mean, p.mean[..., 1:])
    assert torch.isfinite(torch.autograd.grad(p.mean.sum(), X)[0]).all()
    ref_point = t.new_tensor([-1.1, -1.1])
    acq = qLogExpectedHypervolumeImprovement(
        model,
        ref_point=ref_point.tolist(),
        partitioning=NondominatedPartitioning(ref_point=ref_point, Y=Y),
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=84),
    )
    candidate, score = optimize_acqf(
        acq,
        t.new_tensor([[0.0], [1.0]]),
        q=2,
        num_restarts=2,
        raw_samples=8,
        options={"maxiter": 10},
    )
    assert candidate.shape == (2, 1)
    assert torch.isfinite(score)
