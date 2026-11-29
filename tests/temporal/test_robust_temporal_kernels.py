"""Reuse robust variational models with explicit temporal covariances."""

import pytest
import torch
from gpytorch.kernels import MaternKernel

from robotorchan.models.robust.contaminated import (
    ContaminatedMultiTaskGP,
    ContaminatedSingleTaskGP,
    MixedContaminatedSingleTaskGP,
)
from robotorchan.models.robust.joint_heteroskedastic import (
    JointHeteroskedasticSingleTaskGP,
    MixedJointHeteroskedasticSingleTaskGP,
)
from robotorchan.models.robust.student_t import (
    MixedStudentTSingleTaskGP,
    StudentTMultiTaskGP,
    StudentTSingleTaskGP,
)
from robotorchan.temporal import make_lmc_kernel, make_temporal_kernel


@pytest.mark.parametrize("cls", [StudentTSingleTaskGP, ContaminatedSingleTaskGP])
def test_robust_temporal_kernel(cls):
    t = torch.linspace(0, 1, 9, dtype=torch.double)[:, None]
    y = t.sin()
    y[3] += 2
    kernel = make_temporal_kernel("matern").double()
    model = cls(t, y, covar_module=kernel, num_inducing=5)
    assert model.response_model.model.covar_module is kernel
    model.fit(steps=4)
    p = model.posterior(t.new_tensor([[[0.4], [1.1]]]))
    assert p.mean.shape == (1, 2, 1)
    assert torch.isfinite(p.mean).all()


@pytest.mark.parametrize("cls", [StudentTMultiTaskGP, ContaminatedMultiTaskGP])
def test_robust_lmc_kernel(cls):
    t = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    X = torch.cat((t, (torch.arange(8) % 2).to(t)[:, None]), dim=-1)
    kernel = make_lmc_kernel(
        [make_temporal_kernel("matern"), make_temporal_kernel("rbf")],
        num_tasks=2,
        task_dim=1,
    ).double()
    model = cls(X, t.sin(), task_feature=1, covar_module=kernel, num_inducing=5)
    assert model.response_model.model.covar_module is kernel
    model.fit(steps=3)
    assert torch.isfinite(model.posterior(X[:2]).mean).all()


@pytest.mark.parametrize(
    "cls",
    [
        MixedStudentTSingleTaskGP,
        MixedContaminatedSingleTaskGP,
        MixedJointHeteroskedasticSingleTaskGP,
    ],
)
def test_mixed_temporal_factory(cls):
    t = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    X = torch.cat((t, (torch.arange(8) % 2).to(t)[:, None]), dim=-1)

    def factory(batch_shape, ard_num_dims, active_dims):
        return MaternKernel(
            nu=1.5, batch_shape=batch_shape, ard_num_dims=ard_num_dims, active_dims=active_dims
        )

    model = cls(X, t.sin(), cat_dims=[1], cont_kernel_factory=factory, num_inducing=5)
    if cls is MixedJointHeteroskedasticSingleTaskGP:
        loss = model.training_loss()
        loss.backward()
        assert torch.isfinite(loss)
    else:
        model.fit(steps=3)
    assert torch.isfinite(model.posterior(X[:2]).mean).all()


def test_joint_heteroskedastic_separate_time_kernels():
    t = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    response = make_temporal_kernel("matern").double()
    noise = make_temporal_kernel("rbf").double()
    model = JointHeteroskedasticSingleTaskGP(
        t, t.sin(), covar_module=response, noise_covar_module=noise, num_inducing=5
    )
    assert model.response_model.model.covar_module is response
    assert model.noise_model.model.covar_module is noise
    loss = model.training_loss()
    loss.backward()
    assert torch.isfinite(loss)
    assert (model.predicted_noise(t[:2]) > 0).all()
