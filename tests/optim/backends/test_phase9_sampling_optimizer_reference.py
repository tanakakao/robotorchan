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


def test_sampling_result_does_not_retain_candidate_or_score_pool_storage():
    samples = torch.arange(128, dtype=torch.double).reshape(16, 2, 4)
    scores = torch.arange(16, dtype=samples.dtype)
    candidate, score = select_best_sampled_batch(FixedScores(scores), samples)
    torch.testing.assert_close(candidate, samples[-1])
    torch.testing.assert_close(score, scores[-1])
    assert candidate.untyped_storage().nbytes() == candidate.numel() * candidate.element_size()
    assert score.untyped_storage().nbytes() == score.element_size()
    samples[-1].zero_()
    scores[-1] = -1
    assert candidate[0, 0] == 120
    assert score == 15


@pytest.mark.parametrize("method", ["random", "sobol"])
def test_sampling_batch_limit_preserves_seeded_joint_q_batch(method):
    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    target = bounds.new_tensor([[0.25, 0.75], [0.8, 0.75]])
    sizes = []

    class RecordedQuadratic(NegativeQuadratic):
        def forward(self, X):
            sizes.append(X.shape[0])
            assert X.shape[-2:] == (2, 2)
            assert torch.all(X[..., 1] == 0.75)
            return super().forward(X)

    kwargs = {
        "q": 2,
        "optimizer": method,
        "seed": 17,
        "raw_samples": 23,
        "fixed_features": {1: 0.75},
    }
    expected = optimize_acqf(NegativeQuadratic(target), bounds, **kwargs)
    actual = optimize_acqf(
        RecordedQuadratic(target), bounds, optimizer_options={"batch_limit": 5}, **kwargs
    )
    assert sizes == [5, 5, 5, 5, 3]
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_sampling_batch_limit_preserves_first_negative_infinite_tie():
    samples = torch.arange(7, dtype=torch.double).reshape(7, 1, 1)

    class ZeroLogUtility(AcquisitionFunction):
        def forward(self, X):
            return X.new_full(X.shape[:-2], -torch.inf)

    candidate, score = select_best_sampled_batch(
        ZeroLogUtility(model=None), samples, batch_limit=2
    )
    torch.testing.assert_close(candidate, samples[0])
    assert torch.isneginf(score)


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_sampling_rejects_invalid_batch_limit(invalid):
    samples = torch.zeros(4, 1, 1, dtype=torch.double)
    with pytest.raises(ValueError, match="batch_limit"):
        select_best_sampled_batch(NegativeQuadratic(samples[0]), samples, batch_limit=invalid)


def test_sampling_batch_limit_rejects_nonfinite_score_in_later_chunk():
    samples = torch.arange(7, dtype=torch.double).reshape(7, 1, 1)

    class InvalidLast(AcquisitionFunction):
        def forward(self, X):
            values = X[..., 0, 0]
            return torch.where(values == 6, torch.nan, values)

    with pytest.raises(FloatingPointError, match="acquisition values"):
        select_best_sampled_batch(InvalidLast(model=None), samples, batch_limit=2)
