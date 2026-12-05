"""Regression tests for temporal graph GP and finite discrete optimization."""

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.models.temporal.combinatorial import (
    TemporalBinaryGraphGP,
    make_temporal_binary_graph_gp,
)
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.temporal_combinatorial import optimize_temporal_discrete


def data():
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 1.0], [0.2, 1.0, 0.0], [0.3, 1.0, 1.0]],
        dtype=torch.double,
    )
    y = x[:, 1:2] + x[:, 2:3] - x[:, :1]
    return x, y


def test_graph_covariance_and_posterior():
    x, y = data()
    model = TemporalBinaryGraphGP(x, y, time_lengthscale=0.3)
    query = x.new_tensor([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 1.0, 0.0]])
    matrix = model.covar_module(query).to_dense()
    correlation = matrix / matrix.diagonal().unsqueeze(-1)
    torch.testing.assert_close(correlation[0, 1], x.new_tensor(-1.0).exp())
    assert 0 < correlation[0, 2] < 1
    assert torch.linalg.eigvalsh(matrix).min() > 0
    model.fit(optimizer_kwargs={"options": {"maxiter": 3}})
    posterior = model.posterior(query.unsqueeze(0))
    assert posterior.mean.shape == (1, 3, 1)
    assert torch.isfinite(posterior.variance).all()
    invalid = query.clone()
    invalid[0, 1] = 0.5
    with pytest.raises(ValueError, match="binary"):
        model.posterior(invalid)


def test_graph_history_ignores_unavailable_outcomes():
    x, y = data()
    arrivals = x.new_tensor([0.0, 0.1, 0.8, 0.9])
    changed = y.clone()
    changed[2:] = 1000
    kwargs = {"decision_time": 0.5, "available_times": arrivals}
    first = make_temporal_binary_graph_gp(x, y, **kwargs)
    second = make_temporal_binary_graph_gp(x, changed, **kwargs)
    torch.testing.assert_close(first.raw_train_X, x[:2])
    torch.testing.assert_close(first.raw_train_Y, second.raw_train_Y)
    query = x.new_tensor([[0.6, 1.0, 0.0]])
    torch.testing.assert_close(first.posterior(query).mean, second.posterior(query).mean)
    window = make_temporal_binary_graph_gp(x, y, max_count=1, **kwargs)
    torch.testing.assert_close(window.raw_train_X, x[1:2])


@pytest.mark.parametrize("q", [1, 2])
def test_native_acquisition_on_finite_binary_pool(q):
    x, y = data()
    model = TemporalBinaryGraphGP(x, y).eval()
    designs = x[:, 1:]
    bounds = x.new_tensor([[0, 0, 0], [1, 1, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(1, 2))
    acq = make_dynamic_acquisition(model, method="ucb", q=q)
    torch.manual_seed(9)
    candidate, value = optimize_temporal_discrete(
        acq,
        designs,
        bounds,
        decision_time=0.4,
        target_time=0.6,
        variable_space=space,
        evaluated_X=x,
        pending_X=x.new_tensor([[0.6, 0.0, 0.0]]),
        q=q,
    )
    assert candidate.shape == (q, 3)
    assert torch.all(candidate[:, 0] == 0.6)
    assert torch.all(candidate[:, 1:].sum(-1) > 0)
    assert len(torch.unique(candidate, dim=0)) == q
    assert torch.isfinite(value)


def test_ordered_batches_and_context_exclusion():
    x, y = data()
    model = TemporalBinaryGraphGP(x, y)

    class Utility(AcquisitionFunction):
        def forward(self, X):
            return X[..., 1].sum(-1)

    bounds = x.new_tensor([[0, 0, 0], [1, 3, 1]])
    space = MixedVariableSpace(bounds, integer_dims=(1,), categorical_values={2: (0, 1)})
    designs = x.new_tensor([[0], [1], [2], [3], [3]])
    constraints = CandidateConstraints(
        inequality_constraints=((torch.tensor([[0, 1], [1, 1]]), x.new_tensor([-1, 1]), 1.0),)
    )
    kwargs = {
        "decision_time": 0.3,
        "target_time": 0.5,
        "context_indices": (2,),
        "context": x.new_tensor([1]),
        "variable_space": space,
        "pending_X": x.new_tensor([[0.5, 3, 0]]),
        "evaluated_X": x.new_tensor([[0.1, 2, 1]]),
        "constraints": constraints,
        "q": 2,
    }
    candidate, value = optimize_temporal_discrete(Utility(model), designs, bounds, **kwargs)
    torch.testing.assert_close(candidate, x.new_tensor([[0.5, 1, 1], [0.5, 2, 1]]))
    torch.testing.assert_close(value, x.new_tensor(3))
    with pytest.raises(ValueError, match="max_batches"):
        optimize_temporal_discrete(Utility(model), designs, bounds, max_batches=1, **kwargs)
    candidate, _ = optimize_temporal_discrete(
        Utility(model), designs, bounds, exclude_previous_times=True, **kwargs
    )
    torch.testing.assert_close(candidate[:, 1], x.new_tensor([0, 1]))
