"""Focused tests for q=1 safe candidate optimization."""

import pytest
import torch

import robotorchan.optim as optim
from robotorchan.optim.safety.expansion import propose_safe_expansion
from robotorchan.optim.safety.selection import optimize_safe_acqf
from robotorchan.optim.safety.workflow import SafeBOWorkflow
from robotorchan.semantics import ContinuousConstraint


class _Posterior:
    def __init__(self, mean: torch.Tensor) -> None:
        self.mean = mean
        self.variance = torch.zeros_like(mean)


class _SafetyModel:
    def posterior(self, X: torch.Tensor) -> _Posterior:
        return _Posterior(X[..., :1])


class _Acquisition:
    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        return X[..., 0, 0]


def test_selects_only_safe_candidates() -> None:
    candidate, value = optimize_safe_acqf(
        _Acquisition(),
        _SafetyModel(),
        torch.tensor([[0.0], [1.0]]),
        (ContinuousConstraint(0, 0.4),),
        num_samples=64,
        seed=7,
    )
    assert candidate.shape == (1, 1)
    assert candidate.item() <= 0.4
    assert value.item() <= 0.4


def test_empty_safe_pool_raises() -> None:
    with pytest.raises(RuntimeError, match="No posterior-safe candidates"):
        optimize_safe_acqf(
            _Acquisition(),
            _SafetyModel(),
            torch.tensor([[0.0], [1.0]]),
            (ContinuousConstraint(0, -1.0),),
            num_samples=16,
            seed=7,
        )


def test_safe_optimizer_exports_are_canonical() -> None:
    assert optim.optimize_safe_acqf is optimize_safe_acqf
    assert optim.propose_safe_expansion is propose_safe_expansion
    assert optim.SafeBOWorkflow is SafeBOWorkflow
