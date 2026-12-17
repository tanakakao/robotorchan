"""Reuse native regression active learning with physical residual models."""

import torch
from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance
from botorch.models import ModelListGP

from robotorchan.acquisition.active_learning.epig import qJointExpectedPredictiveInformationGain
from robotorchan.acquisition.active_learning.straddle import qBoundaryVariance, qStraddle
from robotorchan.acquisition.decoupled import qDecoupledExpectedPredictiveInformationGain
from robotorchan.acquisition.temporal.decoupled import TemporalDecoupledInformationGain
from robotorchan.acquisition.temporal.information import (
    TemporalConditionalInformationGain,
    TemporalInformationGain,
    TemporalIntegratedVarianceReduction,
)
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.decoupled import optimize_acqf_decoupled
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.optim.temporal_decoupled import optimize_temporal_decoupled
from robotorchan.physics.means import PhysicsMean
from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory
from robotorchan.workflow.cost_budget import CostBudget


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


def test_spatiotemporal_physical_field_information():
    x = torch.tensor([[0.0, 0.1], [0.2, 0.7], [0.4, 0.4], [0.8, 0.9]], dtype=torch.double)

    def law(z):
        return z[..., 1].square() * torch.exp(-z[..., 0])

    y = law(x).unsqueeze(-1)
    noise = torch.full_like(y, 0.01)
    model = make_dynamic_gp(
        x,
        y,
        decision_time=0.5,
        time_dim=0,
        available_times=x.new_tensor([0.1, 0.3, 0.7, 0.9]),
        train_Yvar=noise,
        mean_module=PhysicsMean(law),
        outcome_transform=None,
    ).eval()
    torch.testing.assert_close(model.train_inputs[0], x[:2])
    reference = x.new_tensor([[0.8, 0.2], [0.8, 0.8], [1.0, 0.5]])
    query = x.new_tensor([[[0.6, 0.2], [0.7, 0.8]], [[0.7, 0.4], [0.9, 0.6]]])
    query.requires_grad_()
    ivr = TemporalIntegratedVarianceReduction(model, reference, observation_variance=0.01)
    information = TemporalInformationGain(model, reference, observation_variance=0.01)
    pending = x.new_tensor([[0.6, 0.5]])
    conditional = TemporalConditionalInformationGain(
        model, reference, observation_variance=0.01, X_pending=pending
    )
    joint = torch.cat((pending.expand(2, -1, -1), query), dim=-2)
    torch.testing.assert_close(
        conditional(query), (information(joint) - information(pending)).clamp_min(0)
    )
    for acq in (ivr, information, conditional):
        value = acq(query)
        assert value.shape == (2,)
        assert (value >= 0).all()
        assert torch.isfinite(torch.autograd.grad(value.sum(), query)[0]).all()
        candidate, score = optimize_acqf(
            acq,
            x.new_tensor([[0.5, 0.0], [1.0, 1.0]]),
            q=1,
            optimizer="sobol",
            raw_samples=16,
            seed=18,
        )
        assert candidate.shape == (1, 2)
        assert 0.5 <= candidate[0, 0] <= 1.0
        assert torch.isfinite(score).all()


def test_decoupled_physical_observation_selection():
    x = torch.tensor([[0.0], [0.4], [1.0]], dtype=torch.double)

    def temperature(z):
        return z[..., 0].square()

    def pressure(z):
        return 1.0 - z[..., 0]

    children = []
    for law in (temperature, pressure):
        y = law(x).unsqueeze(-1)
        children.append(
            SingleTaskGP(
                x,
                y,
                train_Yvar=torch.full_like(y, 0.01),
                mean_module=PhysicsMean(law),
                outcome_transform=None,
            ).eval()
        )
    model = ModelListGP(*children).eval()
    target = torch.linspace(0, 1, 7, dtype=x.dtype)[:, None]
    masks = torch.tensor([[True, False], [False, True], [True, True]])
    acq = qDecoupledExpectedPredictiveInformationGain(
        model,
        target,
        masks[:1],
        observation_noise=x.new_tensor([0.01, 0.01]),
        output_weights=x.new_tensor([1.0, 0.0]),
    )
    query = x.new_tensor([[[0.3]], [[0.8]]]).requires_grad_()
    torch.testing.assert_close(acq(query), acq.components[0](query))
    assert torch.isfinite(torch.autograd.grad(acq(query).sum(), query)[0]).all()
    acq.X_evaluation_mask = masks[1:2]
    torch.testing.assert_close(acq(query), x.new_zeros(2))
    acq.X_evaluation_mask = masks[:1]
    pending = x.new_tensor([[0.5]])
    acq.set_X_pending(pending, masks[:1])
    joint = torch.cat((pending.expand(2, -1, -1), query), dim=-2)
    expected = acq.components[0](joint) - acq.components[0](pending.unsqueeze(0))
    torch.testing.assert_close(acq(query), expected)
    acq.set_X_pending(None)
    candidate, mask, value = optimize_acqf_decoupled(
        acq,
        x.new_tensor([[0.0], [1.0]]),
        masks,
        q=1,
        output_costs=x.new_tensor([1.0, 2.0]),
        optimizer="sobol",
        raw_samples=16,
        seed=19,
    )
    assert candidate.shape == (1, 1)
    assert torch.equal(mask, masks[:1])
    assert torch.isfinite(value).all()


def test_temporal_decoupled_physical_deadline():
    x = torch.tensor([[0.1, 0.2], [0.2, 0.8], [0.4, 0.5]], dtype=torch.double)

    def temperature(z):
        return z[..., 1].square() * torch.exp(-z[..., 0])

    def pressure(z):
        return 1 - z[..., 1] * torch.exp(-z[..., 0])

    laws = (temperature, pressure)
    y = torch.stack([law(x) for law in laws], dim=-1)
    mask = torch.ones_like(y, dtype=torch.bool)
    arrival_times = x.new_tensor([[0.1, 0.1], [0.2, 0.2], [0.4, 0.8]])
    history = TemporalEvaluationHistory(
        X=x,
        Y=y,
        mask=mask,
        start_times=x[:, 0] - 0.05,
        end_times=x[:, 0],
        arrival_times=arrival_times,
        costs=mask.to(x),
    )
    children = []
    for j, law in enumerate(laws):
        train_x, train_y = history.training_data(j, 0.5)
        train_y = train_y.reshape(-1, 1)
        children.append(
            SingleTaskGP(
                train_x,
                train_y,
                train_Yvar=torch.full_like(train_y, 0.01),
                mean_module=PhysicsMean(law),
                outcome_transform=None,
            ).eval()
        )
    model = ModelListGP(*children).eval()
    assert [len(child.train_inputs[0]) for child in children] == [3, 2]
    target = x.new_tensor([[0.9, 0.2], [0.9, 0.8]])
    masks = torch.tensor([[True, False], [False, True], [True, True]])
    information = qDecoupledExpectedPredictiveInformationGain(
        model, target, masks[2:], x.new_tensor([0.01, 0.01])
    )

    def arrival(candidate):
        return candidate[..., 0, None] + candidate.new_tensor([0.05, 0.3])

    acq = TemporalDecoupledInformationGain(
        information, history, decision_time=0.5, deadline=0.7, arrival=arrival
    )
    query = x.new_tensor([[[0.6, 0.3]], [[0.6, 0.7]]])
    torch.testing.assert_close(acq(query), 0.5 * information.components[0](query))
    acq.X_evaluation_mask = masks[1:2]
    torch.testing.assert_close(acq(query), x.new_zeros(2))
    acq.X_evaluation_mask = masks[2:]
    budget = CostBudget(3.0)
    candidate, selected, value, cost = optimize_temporal_decoupled(
        acq,
        x.new_tensor([[0.5, 0.0], [1.0, 1.0]]),
        masks,
        decision_time=0.5,
        evaluation_time=0.6,
        output_costs=x.new_tensor([[1.0, 2.0]]),
        budget=budget,
        optimizer="sobol",
        raw_samples=16,
        seed=20,
    )
    torch.testing.assert_close(candidate[:, 0], x.new_tensor([0.6]))
    assert torch.equal(selected, masks[:1])
    assert cost.item() == 1.0
    assert torch.isfinite(value).all()
    assert budget.spent == 0 and budget.reserved == 0
