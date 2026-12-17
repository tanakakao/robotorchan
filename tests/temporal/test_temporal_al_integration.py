import pytest
import torch

from robotorchan.acquisition.temporal.information import (
    TemporalConditionalInformationGain,
    TemporalConditionalLevelSetReduction,
    TemporalInformationGain,
    TemporalLevelSetReduction,
)
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.temporal_active import run_temporal_al


@pytest.mark.parametrize("q", [1, 2])
@pytest.mark.parametrize("method", ["information", "level_set"])
def test_pending_gaussian_acquisition(q, method):
    X = torch.tensor([[0.0, 0.1], [0.2, 0.5], [0.4, 0.9]], dtype=torch.double)
    model = make_dynamic_gp(X, X[:, 1:2], decision_time=0.4).eval()
    reference = X.new_tensor([[0.8, 0.2], [0.9, 0.7]])
    pending = X.new_tensor([[0.6, 0.2]])
    candidate = X.new_tensor([[0.6, 0.2], [0.6, 0.7]])[:q].unsqueeze(0)
    if method == "information":
        base_cls = TemporalInformationGain
        conditional_cls = TemporalConditionalInformationGain
        kwargs = {}
    else:
        base_cls = TemporalLevelSetReduction
        conditional_cls = TemporalConditionalLevelSetReduction
        kwargs = {"threshold": 0.5}
    base = base_cls(model, reference, observation_variance=0.01, **kwargs)
    conditional = conditional_cls(
        model, reference, observation_variance=0.01, X_pending=pending, **kwargs
    )
    joint = torch.cat((pending.unsqueeze(0), candidate), dim=-2)
    expected = base(joint) - base(pending.unsqueeze(0))
    torch.testing.assert_close(conditional(candidate), expected.clamp_min(0))
    candidate.requires_grad_()
    gradient = torch.autograd.grad(conditional(candidate).sum(), candidate)[0]
    assert torch.isfinite(gradient).all()
    conditional.set_X_pending(None)
    torch.testing.assert_close(conditional(candidate), base(candidate))


@pytest.mark.parametrize("optimizer", ["random", "sobol", "de"])
@pytest.mark.parametrize("q", [1, 2])
def test_mixed_context_pending_optimizer(optimizer, q):
    X = torch.tensor(
        [[0.0, 0.2, 0, 0.1], [0.1, 0.4, 1, 0.2], [0.2, 0.6, 0, 0.3]],
        dtype=torch.double,
    )
    bounds = X.new_tensor([[0, 0, 0, 0], [1, 1, 1, 1]])
    space = MixedVariableSpace(bounds, categorical_values={2: [0, 1]})
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([1]), X.new_tensor([1]), 0.2),)
    )
    future = X.clone()
    future[:, 0] = 0.9
    pending_counts = []

    def fit_model(x, y, clock):
        return make_dynamic_gp(x, y, decision_time=clock, cat_dims=[2])

    def acquisition(model, clock, target, pending):
        pending_counts.append(len(pending))
        return TemporalConditionalInformationGain(
            model, future, observation_variance=0.01, X_pending=pending
        )

    options = {}
    if optimizer == "de":
        options = {"optimizer_options": {"options": {"maxiter": 2, "popsize": 4}}}
    result = run_temporal_al(
        X,
        X[:, 1:2],
        bounds,
        decision_times=X.new_tensor([0.3, 0.5]),
        target_times=X.new_tensor([0.4, 0.6]),
        available_times=X.new_tensor([0.7, 0.8]),
        initial_available_times=X[:, 0],
        fit_model=fit_model,
        make_acquisition=acquisition,
        evaluate=lambda z: z[:, 1:2],
        context_indices=(3,),
        contexts=X.new_tensor([[0.25], [0.75]]),
        variable_space=space,
        constraints=constraints,
        optimizer=optimizer,
        optimizer_kwargs=options,
        q=q,
        num_candidates=32,
    )
    assert pending_counts == [0, q]
    assert result.training_counts.tolist() == [3, 3]
    expected_times = result.target_times[:, None].expand(-1, q)
    torch.testing.assert_close(result.candidates[..., 0], expected_times)
    expected_context = X.new_tensor([[0.25], [0.75]]).expand(-1, q)
    torch.testing.assert_close(result.candidates[..., 3], expected_context)
    assert (result.candidates[..., 1] >= 0.2 - 1e-6).all()
    assert ((result.candidates[..., 2] == 0) | (result.candidates[..., 2] == 1)).all()
    assert torch.isfinite(result.acquisition_values).all()
