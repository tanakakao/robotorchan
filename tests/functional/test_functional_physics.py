"""Physical mean, time availability and correlated integral observations."""

import runpy
from pathlib import Path

import pytest
import torch
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultitaskMultivariateNormal

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    condition_on_curve_integrals,
    coordinate_posterior,
    curve_covariance,
    curve_integral_moments,
    make_function_to_function_gp,
    make_functional_output_gp,
)
from robotorchan.physics import PhysicsMean

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "functional_physics.py"


@pytest.mark.parametrize("paired", [False, True])
def test_physical_mean_preserves_units_and_missing_rows(paired):
    t = torch.tensor([0.0, 0.1, 1.0], dtype=torch.double)
    x = t.new_tensor([[1.0], [2.0]])
    y = 300 + x * t
    y[0, 1] = torch.nan
    data = FunctionalData(t, y, mask=y.isfinite(), grid_unit="s", units=("K",))
    mean = PhysicsMean(lambda rows: 300 + rows[..., 0] * rows[..., -1])
    if paired:
        profiles = FunctionalData(t, x + t)
        model = make_function_to_function_gp(profiles, data, covariates=x, mean_module=mean)
        query = torch.cat([x, x + t], -1)
    else:
        model = make_functional_output_gp(x, data, mean_module=mean)
        query = x
    assert model.raw_train_X.size(0) == 5
    out = coordinate_posterior(model, query, t)
    torch.testing.assert_close(out.mean, 300 + x * t)
    with pytest.raises(ValueError, match="coordinate mode"):
        make_functional_output_gp(
            x, data, mean_module=mean, basis=FunctionalBasis.piecewise_linear(t, t)
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_area_update_matches_independent_gaussian_solve(dtype):
    t = torch.tensor([0.0, 0.25, 1.0, 2.0], dtype=dtype)
    mean = torch.arange(16, dtype=dtype).reshape(2, 2, 4)
    cov = torch.eye(8, dtype=dtype) + 0.5
    posterior = GPyTorchPosterior(MultitaskMultivariateNormal(mean, cov.expand(2, 8, 8)))
    area, variance = curve_integral_moments(posterior, t, interval=(0, 2))
    torch.testing.assert_close(area, torch.trapezoid(mean[..., :3], t[:3]))
    # Each integral contains a shared offset plus independent point errors.
    w = t.new_tensor([0.125, 0.5, 0.375, 0])
    expected = torch.eye(2, dtype=dtype) * (w @ w) + 0.5
    torch.testing.assert_close(variance, expected.expand(2, 2, 2))
    observed = area.flip(-1) + t.new_tensor([1.0, -0.25])
    noise = t.new_tensor([[0.1, 0.2], [0.3, 0.4]])
    updated = condition_on_curve_integrals(
        posterior, t, observed, noise, indices=torch.tensor([1, 0]), interval=(0, 2)
    )
    h = torch.block_diag(w, w).flip(0)
    gain = torch.linalg.solve(h @ cov @ h.T + torch.diag_embed(noise), (h @ cov).expand(2, 2, 8)).mT
    diff = (observed - area.flip(-1)).unsqueeze(-1)
    torch.testing.assert_close(updated.mean, mean + (gain @ diff).reshape_as(mean))
    torch.testing.assert_close(curve_covariance(updated), cov - gain @ h @ cov)
    torch.testing.assert_close(posterior.mean, mean)


def test_one_sensor_updates_other_design_and_future():
    t = torch.tensor([0.0, 1.0, 2.0], dtype=torch.double)
    mean = t.new_zeros(2, 3)
    cov = torch.eye(6, dtype=t.dtype) + 1
    posterior = GPyTorchPosterior(MultitaskMultivariateNormal(mean, cov))
    updated = condition_on_curve_integrals(
        posterior, t, t.new_ones(1), t.new_tensor([0.5]), indices=torch.tensor([0]), interval=(0, 1)
    )
    torch.testing.assert_close(updated.mean[1, 2], t.new_tensor(0.5))
    assert updated.variance[1, 2] < posterior.variance[1, 2]
    with pytest.raises(ValueError, match="positive"):
        condition_on_curve_integrals(posterior, t, t[:2], t[:2])
    with pytest.raises(ValueError, match="indices"):
        curve_integral_moments(posterior, t, interval=(0, 3))
    with pytest.raises(ValueError, match="matching"):
        curve_integral_moments(posterior, t[:-1])


def test_unavailable_readings_cannot_change_forecast():
    example = runpy.run_path(str(EXAMPLE))
    t = torch.tensor([0.0, 0.5, 1.0, 1.5, 1.9, 2.0, 2.5, 3.0], dtype=torch.double)
    settings = t.new_tensor([[3.0], [3.5]])
    readings = example["response"](settings, t)
    sensor = torch.trapezoid(readings[:1, :5], t[:5])
    with pytest.raises(ValueError, match="forecast origin"):
        example["forecast"](readings, settings, t, sensor, area_available=2.0)
    original, test = example["forecast"](readings, settings, t, sensor)
    readings[:, t + 0.15 >= 2] = torch.nan
    replay, _ = example["forecast"](readings, settings, t, sensor)
    assert test.tolist() == [5, 6, 7]
    torch.testing.assert_close(replay.mean, original.mean)
    torch.testing.assert_close(curve_covariance(replay), curve_covariance(original))


def test_forecast_example():
    report = runpy.run_path(str(EXAMPLE))["run"]()
    assert report["corrected_rmse_K"] < 0.4
    assert all(sd > 0 for sd in report["area_sd_Ks"])
    lo, hi = report["first_peak_90pct_K"]
    assert 0 < lo < hi


def test_integral_gradient_and_unit_scaling():
    t = torch.tensor([0.0, 0.2, 1.0], dtype=torch.double)
    y = (t[None] + 2).requires_grad_()
    posterior = GPyTorchPosterior(MultitaskMultivariateNormal(y, torch.eye(3, dtype=t.dtype)))
    mean, cov = curve_integral_moments(posterior, t)
    ms_mean, ms_cov = curve_integral_moments(posterior, t * 1000)
    torch.testing.assert_close(ms_mean, mean * 1000)
    torch.testing.assert_close(ms_cov, cov * 1e6)
    torch.testing.assert_close(
        torch.autograd.grad(mean.sum(), y)[0], t.new_tensor([[0.1, 0.5, 0.4]])
    )
    seconds = condition_on_curve_integrals(posterior, t, t.new_tensor([2.1]), t.new_tensor([0.1]))
    ms = condition_on_curve_integrals(
        posterior, t * 1000, t.new_tensor([2100]), t.new_tensor([1e5])
    )
    torch.testing.assert_close(seconds.mean, ms.mean)
    torch.testing.assert_close(curve_covariance(seconds), curve_covariance(ms))
