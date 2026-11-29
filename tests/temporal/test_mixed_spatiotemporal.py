"""Mixed design variables, fixed time, and joint LMC candidate proposals."""

import torch
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.models.kernels.categorical import CategoricalKernel
from botorch.optim import optimize_acqf_mixed
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning

from robotorchan.acquisition.active_learning.variance import qPosteriorVariance
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal import LongFormatMultiOutputGP
from robotorchan.temporal import (
    make_lmc_kernel,
    make_spatiotemporal_kernel,
    make_temporal_kernel,
    temporal_task_rows,
)


def test_mixed_space_time_lmc_fixed_time_q2_bo_and_al():
    torch.manual_seed(87)
    X = torch.rand(12, 3, dtype=torch.double)
    X[:, 2] = torch.arange(12) % 2
    y = torch.stack(
        (
            torch.sin(4 * X[:, 0]) + X[:, 1] + 0.3 * X[:, 2],
            torch.cos(4 * X[:, 0]) - X[:, 1] - 0.2 * X[:, 2],
        ),
        dim=-1,
    )
    data = temporal_task_rows(X, y)
    space_time = make_spatiotemporal_kernel(time_dim=0, spatial_dims=(1,))
    categorical = CategoricalKernel(active_dims=(2,), ard_num_dims=1)
    kernel = make_lmc_kernel(
        [space_time * categorical, make_temporal_kernel("matern")],
        num_tasks=2,
        task_dim=3,
    ).double()
    scalar = SingleTaskGP(data.X, data.Y, covar_module=kernel)
    scalar.fit(optimizer_kwargs={"options": {"maxiter": 6}})
    model = LongFormatMultiOutputGP(scalar, X.new_tensor([0, 1]))
    ref = X.new_tensor([-2.0, -2.0])
    bo = qLogExpectedHypervolumeImprovement(
        model,
        ref_point=ref.tolist(),
        partitioning=NondominatedPartitioning(ref_point=ref, Y=y),
        sampler=SobolQMCNormalSampler(torch.Size([16]), seed=87),
    )
    al = qPosteriorVariance(model, output_index=1)
    for acq in (bo, al):
        candidate, score = optimize_acqf_mixed(
            acq,
            bounds=X.new_tensor([[0, 0, 0], [1.2, 1, 1]]),
            q=2,
            num_restarts=2,
            raw_samples=8,
            fixed_features_list=[{0: 1.1, 2: 0.0}, {0: 1.1, 2: 1.0}],
            options={"maxiter": 5},
        )
        assert candidate.shape == (2, 3)
        torch.testing.assert_close(candidate[:, 0], X.new_full((2,), 1.1))
        assert ((candidate[:, 2] == 0) | (candidate[:, 2] == 1)).all()
        assert torch.isfinite(score)
        assert model.posterior(candidate).mean.shape == (2, 2)
