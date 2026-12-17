"""Phase 9 sampling-optimizer reference for known acquisition maximizers."""

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from robotorchan.optim import optimize_acqf
from robotorchan.optim.backends.sampling import (
    sample_candidate_batches,
    select_best_sampled_batch,
)


class NegativeQuadratic(AcquisitionFunction):
    """A deterministic q-batch objective with a known global maximum of zero."""

    def __init__(self, target: Tensor) -> None:
        super().__init__(model=None)
        self.target = target

    def forward(self, X: Tensor) -> Tensor:
        return -(X - self.target).square().sum(dim=(-1, -2))


@pytest.mark.parametrize("method", ["random", "sobol"])
def test_sampling_optimizer_selects_independent_reference_argmax(method: str) -> None:
    """Verify selection, bounds and returned score against an explicit candidate pool."""
    bounds = torch.tensor([[-2.0, 1.0], [3.0, 5.0]], dtype=torch.float64)
    target = torch.tensor([[0.3, 2.7], [1.1, 4.2]], dtype=torch.float64)
    objective = NegativeQuadratic(target)
    seed = 29
    count = 128

    candidates = sample_candidate_batches(bounds, count, q=2, method=method, seed=seed)
    independent_scores = -((candidates - target) ** 2).sum(dim=(-1, -2))
    best_index = int(independent_scores.argmax())
    expected_candidate = candidates[best_index]
    expected_score = independent_scores[best_index]

    actual_candidate, actual_score = optimize_acqf(
        objective,
        bounds,
        q=2,
        optimizer=method,
        seed=seed,
        optimizer_options={"num_samples": count},
    )

    assert actual_candidate.shape == (2, 2)
    assert torch.all(actual_candidate >= bounds[0])
    assert torch.all(actual_candidate <= bounds[1])
    torch.testing.assert_close(actual_candidate, expected_candidate, atol=0, rtol=0)
    torch.testing.assert_close(actual_score, expected_score, atol=1e-12, rtol=1e-12)
    assert actual_score <= 0


class FixedScores(AcquisitionFunction):
    def __init__(self, scores: Tensor) -> None:
        super().__init__(model=None)
        self.scores = scores

    def forward(self, X: Tensor) -> Tensor:
        return self.scores.to(X)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_sampling_rejects_invalid_acquisition_scores(invalid):
    samples = torch.tensor([[[0.2]], [[0.8]]], dtype=torch.double)
    with pytest.raises(FloatingPointError, match="acquisition values"):
        select_best_sampled_batch(FixedScores(samples.new_tensor([0.0, invalid])), samples)


def test_sampling_preserves_negative_infinite_log_utility():
    samples = torch.tensor([[[0.2]], [[0.8]]], dtype=torch.double)
    candidate, score = select_best_sampled_batch(
        FixedScores(samples.new_tensor([-torch.inf, -3.0])), samples
    )
    torch.testing.assert_close(candidate, samples[1])
    torch.testing.assert_close(score, samples.new_tensor(-3.0))


@pytest.mark.parametrize("method", ["random", "sobol"])
@pytest.mark.parametrize("fixed", [float("nan"), float("inf"), -0.1, 1.1])
def test_sampling_rejects_invalid_fixed_coordinates(method, fixed):
    bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    with pytest.raises(ValueError, match="finite and within bounds"):
        optimize_acqf(
            NegativeQuadratic(bounds[:1]),
            bounds,
            q=1,
            optimizer=method,
            raw_samples=8,
            fixed_features={0: fixed},
        )


@pytest.mark.parametrize("method", ["random", "sobol"])
def test_sampling_rejects_unrepresentable_bounds_width(method):
    limit = torch.finfo(torch.float32).max
    bounds = torch.tensor([[-limit], [limit]], dtype=torch.float32)
    with pytest.raises(ValueError, match="widths must be finite"):
        sample_candidate_batches(bounds, 8, q=1, method=method)
