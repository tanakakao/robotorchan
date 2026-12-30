"""Posterior-weighted simulator selection at fixed observations."""

import runpy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from torch.distributions import Independent, Normal, Uniform, transforms

from robotorchan.acquisition.active_learning.functional import qFunctionalVariance
from robotorchan.inverse import (
    BoTorchForward,
    InversePosterior,
    InverseProblem,
    make_inverse_variance_reduction,
)


@pytest.fixture
def target():
    x = torch.tensor([[0.0], [0.4], [1.0]], dtype=torch.double)
    gp = SingleTaskGP(x, x.square(), torch.full_like(x, 0.01))
    y = x.new_tensor([0.36])
    problem = InverseProblem(
        parameter_dim=1, forward=BoTorchForward(gp), observed=y, bounds=x[[0, 2]]
    )
    return InversePosterior(
        problem=problem,
        prior=Independent(Normal(y, 0.4), 1),
        noise=y.new_tensor([[0.05]]),
        marginalize_surrogate=True,
        transform=transforms.SigmoidTransform(),
    )


def test_physical_weights_and_joint_reduction(target):
    ref = target.problem.observed.new_tensor([[0.1], [0.45], [0.8]], requires_grad=True)
    w = ref.new_tensor([1.0, 0.0, 2.0])
    acq = make_inverse_variance_reduction(
        target, ref, quadrature_weights=w, simulator_variance=0.02
    )
    assert isinstance(acq, qFunctionalVariance)
    assert not acq.target.requires_grad and not acq.reference_points.requires_grad
    gp = target.problem.forward.model
    pred = gp.posterior(ref)
    likelihood = Normal(pred.mean[:, 0], (pred.variance[:, 0] + 0.05).sqrt())
    logp = likelihood.log_prob(target.problem.observed) + target.prior.log_prob(ref)
    expected = (w.log() + logp).softmax(0)
    torch.testing.assert_close(acq.target, expected)
    query = ref.new_tensor([[0.21], [0.7]], requires_grad=True)
    cov = gp.posterior(torch.cat((query, ref))).distribution.covariance_matrix
    system = cov[:2, :2] + 0.02 * torch.eye(2, dtype=ref.dtype)
    delta = cov[2:, :2] @ torch.linalg.solve(system, cov[:2, 2:])
    torch.testing.assert_close(acq(query).squeeze(), delta.diag() @ expected / 2)
    assert torch.autograd.gradcheck(acq, (query,))
    torch.testing.assert_close(acq.measurement_scores(query).flatten(), acq(query[:, None]))
    acq.set_X_pending(query[:1].detach())
    assert acq.measurement_scores(query)[0, 0].isneginf()


def test_optimize_and_update(target):
    ref = torch.linspace(0, 1, 21, dtype=torch.double)[:, None]
    acq = make_inverse_variance_reduction(target, ref, simulator_variance=0.01)
    initial = ref[[4, 14], None]
    candidate, score = optimize_acqf(
        acq,
        target.problem.bounds,
        q=1,
        num_restarts=2,
        batch_initial_conditions=initial,
        options={"maxiter": 30},
    )
    assert candidate.shape == (1, 1) and ((candidate >= 0) & (candidate <= 1)).all()
    assert score >= acq(initial).max() - 1e-9
    output = candidate.square()
    _, noise = acq.model.outcome_transform(output, torch.full_like(output, 0.01))
    model = acq.model.condition_on_observations(candidate, output, noise=noise)
    delta = acq.model.posterior(ref).variance - model.posterior(ref).variance
    torch.testing.assert_close(score.squeeze(), delta[:, 0] @ acq.target)
    updated = replace(target, problem=replace(target.problem, forward=BoTorchForward(model)))
    new = make_inverse_variance_reduction(updated, ref, simulator_variance=0.01)
    assert not torch.allclose(acq.target, new.target)
    assert new(candidate) < acq(candidate)


def test_invalid_design_inputs(target):
    ref = target.problem.observed.new_tensor([[0.1], [0.8]])
    make = make_inverse_variance_reduction
    p = target.problem
    with pytest.raises(TypeError, match="BoTorchForward"):
        make(
            replace(target, problem=replace(p, forward=torch.square)), ref, simulator_variance=0.01
        )
    with pytest.raises(ValueError, match="scalar GP"):
        make(
            replace(target, problem=replace(p, observation_operator=torch.exp)),
            ref,
            simulator_variance=0.01,
        )
    with pytest.raises(ValueError, match="prior support"):
        make(
            replace(target, prior=Independent(Uniform(ref[0], ref[1] - 0.1), 1)),
            ref,
            simulator_variance=0.01,
        )
    for bad in (ref[0], ref.float(), ref + 1, ref * torch.nan):
        with pytest.raises(ValueError):
            make(target, bad, simulator_variance=0.01)
    for w in (ref, ref[:, 0] * 0, -ref[:, 0], ref[:, 0] * torch.inf):
        with pytest.raises(ValueError):
            make(target, ref, quadrature_weights=w, simulator_variance=0.01)
    with pytest.raises(ValueError):
        make(target, ref, simulator_variance=0.0)


def test_equal_budget_comparison():
    script = Path(__file__).resolve().parents[2] / "benchmarks/active_learning/inverse_design.py"
    bench = runpy.run_path(str(script))
    initial = []
    for method in bench["METHODS"]:
        rows = list(bench["run"](0, method, 11))
        assert [row["calls"] for row in rows] == [10, 11]
        assert torch.isfinite(torch.tensor(rows[1]["errors"])).all()
        if method != "log_density_ivr":
            initial.append(rows[0]["estimate"])
    assert all(row == initial[0] for row in initial)


def test_log_density_reduction_against_gaussian_integration(target):
    from robotorchan.uq.quadrature import quadrature_rule

    script = Path(__file__).resolve().parents[2] / "benchmarks/active_learning/inverse_design.py"
    bench = runpy.run_path(str(script))
    model = target.problem.forward.model
    pool = target.problem.observed.new_tensor([[0.3], [0.9]])
    ref = pool.new_tensor([[0.15], [0.75]])
    score = bench["log_density_scores"](model, pool, ref, target.prior)
    # Integrate over the prospective noisy log likelihood, conditioning the
    # emulator at each node. The utility is the variance of conditional means.
    rule = quadrature_rule(Normal(pool.new_zeros(()), 1.0), 16)
    for x, value in zip(pool, score, strict=True):
        pred = model.posterior(x[None])
        y = pred.mean + (pred.variance + bench["NOISE"]).sqrt() * rule.inputs
        _, noise = model.outcome_transform(y, torch.full_like(y, bench["NOISE"]))
        updated = model.condition_on_observations(
            x.expand(len(y), 1, 1), y[:, None, :], noise=noise[:, None, :]
        ).posterior(ref)
        density = (
            target.prior.log_prob(ref) + updated.mean[..., 0] + updated.variance[..., 0] / 2
        ).exp()
        centered = density - rule.weights @ density
        expected = rule.weights @ centered.square().sum(-1)
        torch.testing.assert_close(value.exp(), expected, atol=1e-8, rtol=1e-6)
