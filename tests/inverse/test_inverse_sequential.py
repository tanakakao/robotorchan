import pytest
import torch
from torch.distributions import MultivariateNormal

from robotorchan.acquisition import ExperimentalDesignCost, qGaussianParameterInformationGain
from robotorchan.acquisition.active_learning.parameter_design import (
    gaussian_parameter_information_gain,
    gaussian_parameter_posterior_covariance,
)
from robotorchan.inverse import (
    GaussianInverseState,
    InversePosterior,
    InverseProblem,
    LinearObservation,
)
from robotorchan.workflow import CostBudget


def initial():
    mean = torch.tensor([0.4, -0.1], dtype=torch.double)
    return GaussianInverseState(MultivariateNormal(mean, mean.new_tensor([[1, 0.3], [0.3, 2]])))


def test_sequential_correlated_blocks_match_joint_target_and_entropy():
    state = initial()
    prior = state.posterior
    h = prior.mean.new_tensor([[1, 0], [1, -2], [1, 1]])
    y = h.new_tensor([0.1, -0.5, 1.4])
    r = h.new_tensor([[0.5, -0.1, 0], [-0.1, 0.3, 0], [0, 0, 0.2]])
    ids = ["one", "two", "three"]
    joint = state.update(h, y, r, observation_ids=ids)
    gain = 0
    for block in (slice(0, 2), slice(2, 3)):
        cov = state.posterior.covariance_matrix
        gain = gain + gaussian_parameter_information_gain(h[block], cov, r[block, block])
        state = state.update(h[block], y[block], r[block, block], observation_ids=ids[block])
    assert state.observation_ids == joint.observation_ids == frozenset(ids)
    post = state.posterior
    torch.testing.assert_close(post.mean, joint.posterior.mean)
    torch.testing.assert_close(post.covariance_matrix, joint.posterior.covariance_matrix)
    torch.testing.assert_close(
        post.covariance_matrix,
        gaussian_parameter_posterior_covariance(h, prior.covariance_matrix, r),
    )
    torch.testing.assert_close(prior.entropy() - post.entropy(), gain)
    target = InversePosterior(
        problem=InverseProblem(parameter_dim=2, observed=y, forward=LinearObservation(h)),
        prior=prior,
        noise=r,
    )
    # The normalized posterior and the original joint target differ only by a constant.
    torch.testing.assert_close(
        post.log_prob(prior.mean) - post.log_prob(post.mean), target(prior.mean) - target(post.mean)
    )


def test_partial_replay_is_rejected_and_fresh_replicates_are_allowed():
    prior = initial()
    h = prior.posterior.mean.new_tensor([[1, 1]])
    y, r = h.new_ones(1), h.new_ones(1, 1)
    first = prior.update(h, y, r, observation_ids=["a"])
    with pytest.raises(ValueError, match="Duplicate"):
        first.update(
            h.expand(2, 2), y.expand(2), torch.eye(2, dtype=h.dtype), observation_ids=["b", "a"]
        )
    second = first.update(h, y, r, observation_ids=["b"])
    assert not prior.observation_ids and first.observation_ids == {"a"}
    assert second.observation_ids == {"a", "b"}
    assert second.posterior.entropy() < first.posterior.entropy() < prior.posterior.entropy()


def test_pending_cost_is_incremental_and_new_design_uses_updated_state():
    state = initial()
    cov = state.posterior.covariance_matrix
    pending = cov.new_tensor([[1.0, 0.0]])
    choices = cov.new_tensor([[[1.0, 0.0]], [[0.0, 1.0]]], requires_grad=True)

    def acquisition(covariance):
        return qGaussianParameterInformationGain(
            covariance,
            lambda x: x,
            lambda x: torch.eye(x.size(-2), dtype=x.dtype, device=x.device),
        )

    def cost(x):
        return x[..., 0].sum(-1) + x.shape[-2]

    budget = CostBudget(3)
    budget.reserve("a", cost(pending).item())
    rate = ExperimentalDesignCost(acquisition(cov), cost, X_pending=pending)
    scores = rate(choices)
    assert not state.observation_ids
    assert (rate.budget_constraint(budget.remaining)(choices) >= 0).tolist() == [False, True]
    assert torch.isfinite(torch.autograd.grad(scores.sum(), choices)[0]).all()
    budget.settle("a", 2)
    updated = state.update(
        pending, cov.new_tensor([0.2]), cov.new_ones(1, 1), observation_ids=["a"]
    )
    fresh = ExperimentalDesignCost(acquisition(updated.posterior.covariance_matrix), cost)
    torch.testing.assert_close(scores, fresh(choices))
    assert budget.remaining == 1 and updated.observation_ids == {"a"}


@pytest.mark.parametrize("ids", [[], ["a"], ["a", "a"], ["a", " "], ["a", 3], "ab", {"a", "b"}])
def test_invalid_measurement_ids(ids):
    state = initial()
    eye = torch.eye(2, dtype=torch.double)
    with pytest.raises(ValueError):
        state.update(eye, state.posterior.mean, eye, observation_ids=ids)


def test_shape_covariance_and_alignment_checks():
    state = initial()
    eye = torch.eye(2, dtype=torch.double)
    y = state.posterior.mean
    for h, values, r in (
        (eye[None], y, eye),
        (eye[:, :1], y, eye),
        (eye, y[None], eye),
        (eye, y * torch.nan, eye),
        (eye * torch.inf, y, eye),
        (eye.float(), y, eye),
        (eye, y, eye.float()),
        (eye, y, eye[:1]),
        (eye, y, eye * 0),
        (eye, y, eye.new_tensor([[1, 0.1], [0, 1]])),
    ):
        with pytest.raises(ValueError):
            state.update(h, values, r, observation_ids=["a", "b"])
    with pytest.raises(ValueError, match="unbatched"):
        GaussianInverseState(state.posterior.expand((2,)))
    with pytest.raises(TypeError, match="frozenset"):
        GaussianInverseState(state.posterior, {"a"})
    with pytest.raises(ValueError, match="positive definite"):
        GaussianInverseState(MultivariateNormal(y, scale_tril=eye * 0, validate_args=False))


def test_precise_observation_keeps_variance_and_gradient():
    y = torch.ones(1, dtype=torch.double, requires_grad=True)
    h = y.new_ones(1, 1)
    prior = MultivariateNormal(torch.zeros_like(y), h)
    state = GaussianInverseState(prior, frozenset({"old"}))
    updated = state.update(h, y, 1e-20 * h, observation_ids=["precise"])
    assert updated.observation_ids == {"old", "precise"}
    torch.testing.assert_close(updated.posterior.variance, 1e-20 * y, atol=0, rtol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(updated.posterior.mean.sum(), y)[0], y)
    with pytest.raises(ValueError, match="Innovation"):
        state.update(h * 1e200, y, h, observation_ids=["overflow"])
