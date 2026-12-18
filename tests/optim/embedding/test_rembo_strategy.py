"""Tests for the REMBO acquisition search strategy."""

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.analytic import PosteriorMean
from botorch.acquisition.knowledge_gradient import qKnowledgeGradient
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.models import SingleTaskGP
from robotorchan.optim import BAxUSState, BAxUSStrategy, HeSBOStrategy, REMBOStrategy


def _problem(input_dim: int = 6):
    torch.manual_seed(11)
    train_X = torch.rand(12, input_dim, dtype=torch.double)
    train_Y = -((train_X[:, :2] - 0.7) ** 2).sum(dim=-1, keepdim=True)
    bounds = torch.stack(
        [
            torch.zeros(input_dim, dtype=torch.double),
            torch.ones(input_dim, dtype=torch.double),
        ]
    )
    return train_X, train_Y, bounds


def test_embedding_is_reproducible_and_normalized() -> None:
    _, _, bounds = _problem()
    first = REMBOStrategy(bounds, embedding_dim=2, seed=5)
    second = REMBOStrategy(bounds, embedding_dim=2, seed=5)

    torch.testing.assert_close(first.embedding, second.embedding)
    torch.testing.assert_close(
        first.embedding.norm(dim=0),
        torch.ones(2, dtype=torch.double),
    )
    assert first.embedded_bounds.shape == (2, 2)


def test_projection_returns_original_box_points() -> None:
    _, _, bounds = _problem()
    strategy = REMBOStrategy(bounds, embedding_dim=2, embedded_bound=3.0, seed=3)
    Z = torch.tensor([[3.0, -3.0], [-3.0, 3.0]], dtype=torch.double)

    X = strategy.project(Z)

    assert X.shape == (2, 6)
    assert torch.all(bounds[0] <= X)
    assert torch.all(bounds[1] >= X)


def test_projection_is_invariant_to_public_input_units() -> None:
    unit_bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    scaled_bounds = torch.tensor([[-10.0, 100.0], [30.0, 500.0]], dtype=torch.double)
    unit = REMBOStrategy(unit_bounds, embedding_dim=1, seed=13)
    scaled = REMBOStrategy(scaled_bounds, embedding_dim=1, seed=13)
    Z = torch.tensor([[0.6]], dtype=torch.double)

    unit_X = unit.project(Z)
    scaled_X = scaled.project(Z)
    scaled_normalized = (scaled_X - scaled_bounds[0]) / (scaled_bounds[1] - scaled_bounds[0])

    torch.testing.assert_close(unit.embedding, scaled.embedding)
    torch.testing.assert_close(unit_X, scaled_normalized)


def test_seed_none_uses_global_rng_stream() -> None:
    _, _, bounds = _problem()
    torch.manual_seed(101)
    first = REMBOStrategy(bounds, embedding_dim=2)
    torch.manual_seed(102)
    second = REMBOStrategy(bounds, embedding_dim=2)

    assert not torch.equal(first.embedding, second.embedding)


def test_optimize_preserves_original_acquisition_contract() -> None:
    train_X, train_Y, bounds = _problem()
    model = SingleTaskGP(train_X, train_Y)
    acquisition = PosteriorMean(model)
    strategy = REMBOStrategy(
        bounds,
        embedding_dim=2,
        seed=7,
        num_restarts=2,
        raw_samples=16,
    )

    result = strategy.optimize(acquisition, q=1)

    assert result.candidates.shape == (1, 6)
    assert torch.all(bounds[0] <= result.candidates)
    assert torch.all(bounds[1] >= result.candidates)
    assert result.acquisition_value is not None
    torch.testing.assert_close(result.acquisition_value, acquisition(result.candidates).reshape(()))
    assert result.metadata["embedded_candidates"].shape == (1, 2)
    assert result.metadata["clipping_distance"].shape == (1,)
    assert result.metadata["embedding"].shape == (6, 2)


def test_validates_arguments() -> None:
    _, _, bounds = _problem()
    with pytest.raises(ValueError, match="embedding_dim"):
        REMBOStrategy(bounds, embedding_dim=0)
    with pytest.raises(ValueError, match="embedding_dim"):
        REMBOStrategy(bounds, embedding_dim=7)
    with pytest.raises(ValueError, match="embedded_bound"):
        REMBOStrategy(bounds, embedding_dim=2, embedded_bound=0.0)
    with pytest.raises(ValueError, match="num_restarts"):
        REMBOStrategy(bounds, embedding_dim=2, num_restarts=0)
    with pytest.raises(ValueError, match="raw_samples"):
        REMBOStrategy(bounds, embedding_dim=2, raw_samples=0)

    strategy = REMBOStrategy(bounds, embedding_dim=2)
    with pytest.raises(ValueError, match="Z last dimension"):
        strategy.project(torch.zeros(1, 3, dtype=torch.double))
    with pytest.raises(ValueError, match="q must be at least 1"):
        strategy.optimize(PosteriorMean(SingleTaskGP(*_problem()[:2])), q=0)


def _embedded_strategy(name, bounds):
    options = dict(seed=7, num_restarts=2, raw_samples=8, sequential=True)
    if name == "baxus":
        state = BAxUSState(dim=bounds.shape[-1], eval_budget=20, target_dim=2)
        return BAxUSStrategy(bounds, state=state, **options)
    strategy = REMBOStrategy if name == "rembo" else HeSBOStrategy
    return strategy(bounds, embedding_dim=2, **options)


class _PendingAcquisition(AcquisitionFunction):
    def __init__(self, pending):
        super().__init__(model=None)
        self.set_X_pending(pending)

    def forward(self, X):
        return -X.square().sum(dim=(-1, -2))


@pytest.mark.parametrize("name", ["rembo", "hesbo", "baxus"])
@pytest.mark.parametrize("fail", [False, True])
def test_projected_pending_uses_public_space_and_restores(name, fail, monkeypatch):
    bounds = torch.tensor([[0.0, 10.0, 20.0], [1.0, 30.0, 40.0]], dtype=torch.double)
    strategy = _embedded_strategy(name, bounds)
    original = bounds.new_tensor([[0.3, 17.0, 23.0]])
    acquisition = _PendingAcquisition(original)
    Z = bounds.new_tensor([[0.1, -0.2]])

    def fake_optimize(*, acq_function, **kwargs):
        assert acq_function.X_pending is None
        torch.testing.assert_close(acquisition.X_pending, original)
        acq_function.set_X_pending(Z)
        expected = torch.cat((original, strategy.project(Z)), dim=0)
        torch.testing.assert_close(acquisition.X_pending, expected)
        if fail:
            raise RuntimeError("optimizer failed")
        acq_function.set_X_pending(None)
        return torch.cat((Z, -Z)), bounds.new_zeros(2)

    monkeypatch.setattr(f"robotorchan.optim.embedding.{name}.optimize_acqf", fake_optimize)
    if fail:
        with pytest.raises(RuntimeError, match="optimizer failed"):
            strategy.optimize(acquisition, q=2)
    else:
        result = strategy.optimize(acquisition, q=2)
        assert result.candidates.shape == (2, 3)
        torch.testing.assert_close(result.acquisition_value, acquisition(result.candidates))
    torch.testing.assert_close(acquisition.X_pending, original)


@pytest.mark.parametrize("name", ["rembo", "hesbo", "baxus"])
def test_embedded_native_mc_sequential_and_one_shot_boundary(name):
    x, y, bounds = _problem(input_dim=3)
    model = SingleTaskGP(x, y).eval()
    strategy = _embedded_strategy(name, bounds)
    pending = x[:1]
    acquisition = qLogExpectedImprovement(
        model,
        best_f=y.max(),
        sampler=SobolQMCNormalSampler(torch.Size([8]), seed=5),
        X_pending=pending,
    )
    result = strategy.optimize(acquisition, q=2)
    assert result.candidates.shape == (2, 3)
    assert (result.candidates >= bounds[0]).all()
    assert (result.candidates <= bounds[1]).all()
    assert torch.isfinite(result.acquisition_value)
    torch.testing.assert_close(acquisition.X_pending, pending)
    one_shot = qKnowledgeGradient(model, num_fantasies=4)
    with pytest.raises(NotImplementedError, match="One-shot acquisitions"):
        strategy.optimize(one_shot)
