"""Focused tests for context-fixed candidate proposals."""

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction

from robotorchan.optim import ContextualOptimizer


class QuadraticAcquisition(AcquisitionFunction):
    def __init__(self):
        super().__init__(model=None)

    def forward(self, X):
        return -((X[..., 0] - X[..., 1]) ** 2).sum(dim=-1)


def test_context_is_fixed_and_decision_extracted():
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    optimizer = ContextualOptimizer(
        bounds=bounds, decision_indices=(0,), context_indices=(1,), optimizer="sobol"
    )
    candidates, _ = optimizer.optimize(
        acq_function=QuadraticAcquisition(),
        context=torch.tensor([0.7], dtype=torch.double),
        q=1,
        seed=4,
        optimizer_options={"num_samples": 64},
    )
    assert candidates.shape == (1, 2)
    assert torch.allclose(candidates[:, 1], torch.tensor([0.7], dtype=torch.double))
    assert optimizer.extract_decisions(candidates).shape == (1, 1)


@pytest.mark.parametrize("decision,context", [((0,), (0,)), ((0,), ()), ((0,), (2,))])
def test_invalid_partition(decision, context):
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError):
        ContextualOptimizer(bounds=bounds, decision_indices=decision, context_indices=context)


def test_invalid_context_rejected():
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    optimizer = ContextualOptimizer(bounds=bounds, decision_indices=(0,), context_indices=(1,))
    with pytest.raises(ValueError, match="dtype"):
        optimizer.optimize(acq_function=QuadraticAcquisition(), context=torch.tensor([0.5]))
    with pytest.raises(ValueError, match="outside bounds"):
        optimizer.optimize(
            acq_function=QuadraticAcquisition(),
            context=torch.tensor([1.5], dtype=torch.double),
        )


def test_contextual_mixed_transfer_posterior_with_constraints():
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.models import MixedSingleTaskGP
    from botorch.sampling.normal import SobolQMCNormalSampler

    from robotorchan.optim import CandidateConstraints, MixedVariableSpace
    from robotorchan.optim.constraints.evaluation import candidate_is_feasible
    from robotorchan.optim.transfer.rgpe_model import RGPEModel

    x = torch.tensor(
        [[0.1, 0, 0.2], [0.4, 1, 0.7], [0.7, 0, 0.8], [0.9, 1, 0.3]],
        dtype=torch.double,
    )
    y = x[:, :1] + x[:, 1:2] * 0.2 + x[:, 2:3]
    source = MixedSingleTaskGP(x, y + 0.1, cat_dims=[1]).eval()
    target = MixedSingleTaskGP(x, y, cat_dims=[1]).eval()
    model = RGPEModel([source], target, x.new_tensor([0.4, 0.6]))
    acquisition = qLogExpectedImprovement(
        model, best_f=y.max(), sampler=SobolQMCNormalSampler(torch.Size([16]), seed=5)
    )
    bounds = x.new_tensor([[0, 0, 0], [1, 1, 1]])
    space = MixedVariableSpace(bounds, categorical_values={1: (0, 1)})
    constraints = CandidateConstraints(
        nonlinear_inequality_constraints=((lambda batch: 1.5 - batch[:, 0].sum(), False),)
    )
    optimizer = ContextualOptimizer(
        bounds=bounds,
        decision_indices=(0, 1),
        context_indices=(2,),
        optimizer="sobol",
        variable_space=space,
        constraints=constraints,
    )
    candidates, score = optimizer.optimize(
        acq_function=acquisition, context=x.new_tensor([0.7]), q=2, raw_samples=32, seed=9
    )
    assert candidates.shape == (2, 3)
    torch.testing.assert_close(candidates[:, 2], x.new_full((2,), 0.7))
    assert torch.isin(candidates[:, 1], x.new_tensor([0, 1])).all()
    assert candidate_is_feasible(candidates.unsqueeze(0), constraints).all()
    assert torch.isfinite(score).all()
    assert torch.isfinite(model.posterior(candidates).mean).all()
