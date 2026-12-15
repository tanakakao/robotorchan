"""Reuse native regression active learning with physical residual models."""

import torch
from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance

from robotorchan.acquisition.active_learning.epig import qJointExpectedPredictiveInformationGain
from robotorchan.acquisition.active_learning.straddle import qBoundaryVariance, qStraddle
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.physics.means import PhysicsMean


def test_physical_field_active_learning():
    x = torch.tensor([[0.0], [0.4], [1.0]], dtype=torch.double)

    def law(z):
        return z[..., 0].square()

    y = (law(x) + 0.1 * x[:, 0].sin())[:, None]
    model = SingleTaskGP(
        x,
        y,
        train_Yvar=torch.full_like(y, 0.01),
        mean_module=PhysicsMean(law),
        outcome_transform=None,
    ).eval()
    target = torch.linspace(0, 1, 15, dtype=x.dtype)[:, None]
    query = x.new_tensor([[[0.2], [0.7]], [[0.3], [0.8]]]).requires_grad_()
    epig = qJointExpectedPredictiveInformationGain(model, target_X=target, observation_noise=0.01)
    ivr = qNegIntegratedPosteriorVariance(model, mc_points=target)
    for acq in (epig, ivr):
        value = acq(query)
        assert value.shape == (2,)
        assert torch.isfinite(value).all()
        gradient = torch.autograd.grad(value.sum(), query)[0]
        assert torch.isfinite(gradient).all()
        candidates, score = optimize_acqf(
            acq,
            x.new_tensor([[0.0], [1.0]]),
            q=2,
            optimizer="sobol",
            raw_samples=16,
            seed=7,
        )
        assert candidates.shape == (2, 1)
        assert ((candidates >= 0) & (candidates <= 1)).all()
        assert torch.isfinite(score).all()

    # A deterministic prior mean does not change covariance-based design
    # when kernel and noise parameters are held fixed.
    baseline = SingleTaskGP(
        x, y, train_Yvar=torch.full_like(y, 0.01), outcome_transform=None
    ).eval()
    plain = qJointExpectedPredictiveInformationGain(
        baseline, target_X=target, observation_noise=0.01
    )
    torch.testing.assert_close(epig(query), plain(query))


def test_physical_constraint_boundary_learning():
    x = torch.tensor([[0.0], [0.4], [1.0]], dtype=torch.double)

    def law(z):
        return z[..., 0] - 0.65

    residual = law(x) + 0.03 * x[:, 0].sin()
    model = SingleTaskGP(
        x,
        residual[:, None],
        train_Yvar=torch.full_like(residual[:, None], 0.01),
        mean_module=PhysicsMean(law),
        outcome_transform=None,
    ).eval()
    query = x.new_tensor([[[0.1]], [[0.65]], [[0.95]]]).requires_grad_()
    posterior = model.posterior(query)
    mean = posterior.mean.squeeze(-1)
    variance = posterior.variance.squeeze(-1)
    std = variance.sqrt()
    straddle = qStraddle(model, target=0.0)
    boundary = qBoundaryVariance(model, target=0.0)
    torch.testing.assert_close(straddle(query), (1.96 * std - mean.abs()).mean(dim=-1))
    proximity = torch.exp(-0.5 * (mean / std).square())
    torch.testing.assert_close(boundary(query), (variance * proximity).mean(dim=-1))
    for acq in (straddle, boundary):
        scores = acq(query)
        assert scores[1] > scores[0]
        assert torch.isfinite(torch.autograd.grad(scores.sum(), query)[0]).all()
        candidates, value = optimize_acqf(
            acq,
            x.new_tensor([[0.0], [1.0]]),
            q=1,
            optimizer="sobol",
            raw_samples=64,
            seed=13,
        )
        assert candidates.shape == (1, 1)
        assert 0.3 < candidates.item() < 0.95
        assert torch.isfinite(value).all()
