"""Physical profile constraints, risk aggregation and feasible hypervolume."""

import runpy
from pathlib import Path

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.utils.multi_objective.pareto import is_non_dominated

from robotorchan.functional import FunctionalBasis
from robotorchan.objectives import CurveMultiObjective, CurveObjective
from robotorchan.optim import optimize_profile_acqf


class HighArea(AcquisitionFunction):
    def __init__(self):
        super().__init__(model=None)

    def forward(self, X):
        return X.sum((-2, -1))


@pytest.fixture
def t():
    return torch.tensor([0, 0.1, 0.4, 1.0], dtype=torch.double)


@pytest.mark.parametrize("area_limit, peak", [(0.30, 0.5), (0.5, 0.7)])
def test_nonuniform_shifted_ramp(t, area_limit, peak):
    basis = FunctionalBasis.piecewise_linear(t, t[[0, 2, 3]])
    shifted = FunctionalBasis(t, basis.matrix, 0.1 + 0.1 * t)
    result = optimize_profile_acqf(
        HighArea(),
        t.new_tensor([[-1, -1, -1], [1, 1, 1]]),
        shifted,
        fixed_endpoints=(0.1, 0.1),
        slope_bounds=t.new_tensor([[-2, -2, -2], [1.5, 1.5, 1.5]]),
        integral_bounds=t.new_tensor([0.1, area_limit]),
        profile_bounds=t.new_tensor([0, 1]),
        num_restarts=2,
        raw_samples=8,
    )
    curve = result.candidates[0]
    torch.testing.assert_close(
        curve, t.new_tensor([0.1, 0.1 + (peak - 0.1) / 4, peak, 0.1]), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(result.metadata["slopes"][0], curve.diff() / t.diff())
    torch.testing.assert_close(result.metadata["integral"][0], torch.trapezoid(curve, t))


def test_invalid_limits(t):
    basis = FunctionalBasis.piecewise_linear(t, t[[0, -1]])
    args = (HighArea(), t.new_tensor([[0, 0], [1, 1]]), basis)
    with pytest.raises(ValueError, match="ordered"):
        optimize_profile_acqf(*args, slope_bounds=t.new_zeros(2, 4))
    with pytest.raises(ValueError, match="integral"):
        optimize_profile_acqf(*args, integral_bounds=t.new_ones(2, 1))
    with pytest.raises(ValueError, match="finite fixed"):
        optimize_profile_acqf(*args, fixed_endpoints=(None, float("nan")))


def test_chance_across_nodes_channels_and_batch(t):
    band = CurveObjective(
        t,
        metric="violation",
        lower=t.new_zeros(4, 2),
        upper=t.new_ones(4, 2),
        channel_weights=t.new_ones(2),
    )
    draws = t.new_zeros(4, 1, 2, 8)
    draws[0, 0, 0, :2] = 2
    draws[1, 0, 0, -1] = -1
    draws[2, 0, 1, 3] = 1.1
    draws[3] = 1
    torch.testing.assert_close(band.band_chance_residual(draws, 0.25), t.new_tensor([[0.25, 0]]))
    joint = band.band_chance_residual(draws, 0.25, joint_batch=True)
    torch.testing.assert_close(joint, t.new_tensor([0.5]))
    draws.requires_grad_()
    smooth = band.band_chance_residual(draws, 0.25, temperature=0.1)
    assert torch.autograd.grad(smooth.sum(), draws)[0].abs().sum() > 0
    with pytest.raises(ValueError, match="draws"):
        band.band_chance_residual(draws[0, 0], 0.1)


def test_multiobjective_shape_and_direction(t):
    objective = CurveMultiObjective(
        CurveObjective(t, metric="area"), CurveObjective(t, metric="energy")
    )
    draws = t.new_ones(3, 2, 4, 4, requires_grad=True)
    scores = objective(draws)
    torch.testing.assert_close(scores, t.new_tensor([1, -1]).expand(3, 2, 4, 2))
    assert torch.autograd.grad(scores.sum(), draws)[0].isfinite().all()
    with pytest.raises(ValueError, match="grid"):
        CurveMultiObjective(CurveObjective(t, t), CurveObjective(t + 1, t))


def test_constrained_noisy_hypervolume_example():
    path = Path(__file__).resolve().parents[2] / "examples" / "functional_constraints.py"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        report = runpy.run_path(str(path))["run"]()
    assert report["measured_feasible"]
    assert report["violation_probability"].item() <= 0.05
    assert is_non_dominated(report["pareto"]).all()
    assert report["final_hv"] > report["initial_hv"] > 0
