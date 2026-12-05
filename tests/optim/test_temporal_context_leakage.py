"""Regression tests for nonanticipative dynamic context decisions."""

import pytest
import torch

from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.dynamic_loop import run_dynamic_bo


@pytest.mark.parametrize("method,q", [("ucb", 1), ("ei", 1), ("ucb", 2), ("ei", 2)])
def test_forecast_proposal_does_not_use_realized_context(method, q):
    dtype = torch.double
    x = torch.tensor(
        [[0.0, 0.1, 0.0], [0.1, 0.8, 1.0], [0.2, 0.5, 0.5]], dtype=dtype
    )
    y = (x[:, 1] - x[:, 2]).square().unsqueeze(-1)
    bounds = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=dtype)
    constraints = CandidateConstraints(
        inequality_constraints=(
            (torch.tensor([1, 2]), torch.tensor([1.0, -1.0], dtype=dtype), 0.0),
        ),
    )

    def run(realized):
        return run_dynamic_bo(
            x,
            y,
            bounds,
            torch.tensor([0.3], dtype=dtype),
            torch.tensor([0.4], dtype=dtype),
            lambda z: (z[:, 1] - z[:, 2]).square().unsqueeze(-1),
            context_indices=(2,),
            contexts=torch.tensor([[realized]], dtype=dtype),
            forecast_scenarios=torch.tensor([[[0.1], [0.3]]], dtype=dtype),
            constraints=constraints,
            method=method,
            q=q,
            num_candidates=32,
            fit_steps=2,
            seed=19,
        )

    low, high = run(0.0), run(1.0)
    torch.testing.assert_close(low.candidates[..., :2], high.candidates[..., :2])
    assert torch.all(low.candidates[..., 1] >= 0.3 - 1e-6)
    assert torch.all(low.candidates[..., 2] == 0.0)
    assert torch.all(high.candidates[..., 2] == 1.0)
    assert torch.all(high.training_counts == low.training_counts)
