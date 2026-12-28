"""Forecast temperature rise in kelvin from a causal sensor history."""

import torch
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels import RBFKernel

from robotorchan.functional import (
    FunctionalData,
    condition_on_curve_integrals,
    coordinate_posterior,
    curve_integral_moments,
    make_functional_output_gp,
)
from robotorchan.objectives import CurveObjective
from robotorchan.physics import PhysicsMean
from robotorchan.temporal import make_temporal_kernel, rolling_origin_splits
from robotorchan.uq import propagate_uncertainty


def physical(rows):
    # Known first-order step response, with a time constant of 1 s.
    return rows[..., 0] * (1 - torch.exp(-rows[..., 1]))


def response(settings, time):
    return settings * (1 - torch.exp(-time)) + 0.4 * torch.sin(1.4 * time)


def forecast(readings, settings, time, area_sensor, *, area_available=1.95):
    if not 1.9 <= area_available < 2.0:
        raise ValueError("Area report must arrive after measurement and before forecast origin.")
    if time[0] != 0 or not (time == 1.9).any():
        raise ValueError("Expected sensor coverage from 0 to 1.9 seconds.")
    end = int(torch.searchsorted(time, time.new_tensor(1.9)))
    train, test = next(
        rolling_origin_splits(
            time, time, origins=[2.0], test_duration=1.1, label_available_times=time + 0.15
        )
    )
    history = FunctionalData(
        time[train],
        readings[:, train],
        domain="time",
        grid_unit="s",
        units=("K",),
        noise_variance=torch.full_like(readings[:, train], 0.0025),
    )
    kernel = RBFKernel(active_dims=(0,)) * make_temporal_kernel(
        "matern", time_dim=1, lengthscale=1.0
    )
    model = make_functional_output_gp(
        settings, history, mean_module=PhysicsMean(physical), covar_module=kernel
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 30}})
    # One independent integral sensor covers the first setting from 0 to 1.9 s.
    # Its report arrives before 2 s, ahead of the last point sensor reading.
    with torch.no_grad():
        joint = coordinate_posterior(model, settings, time, allow_extrapolation=True)
        updated = condition_on_curve_integrals(
            joint,
            time,
            area_sensor,
            time.new_tensor([0.0025]),
            indices=torch.tensor([0], device=time.device),
            interval=(0, end),
        )
        return updated, test


def run():
    time = torch.tensor(
        [0, 0.2, 0.45, 0.7, 1, 1.25, 1.5, 1.75, 1.9, 2.0, 2.3, 2.6, 3.0], dtype=torch.double
    )
    settings = time.new_tensor([[3.0], [3.5]])
    truth = response(settings, time)
    readings = truth + 0.03 * torch.cos(9 * time)
    # Synthetic independent instrument with a 0.01 K s measurement error.
    covered = time <= 1.9
    area_sensor = torch.trapezoid(truth[:1, covered], time[covered]) + 0.01
    updated, test = forecast(readings, settings, time, area_sensor)
    interval = (int(test[0]), int(test[-1]))
    area, cov = curve_integral_moments(updated, time, interval=interval)
    draws = SobolQMCNormalSampler(torch.Size([2048]), seed=17)(updated)
    future = draws[:, 0, test]
    peak = propagate_uncertainty(
        CurveObjective(time[test], metric="peak_height"), future, quantile_levels=(0.05, 0.95)
    )
    predicted = updated.mean[:, test]
    baseline = settings * (1 - torch.exp(-time[test]))
    return {
        "physics_rmse_K": (baseline - truth[:, test]).square().mean().sqrt().item(),
        "corrected_rmse_K": (predicted - truth[:, test]).square().mean().sqrt().item(),
        "area_mean_Ks": area.tolist(),
        "area_sd_Ks": cov.diagonal().sqrt().tolist(),
        "first_peak_90pct_K": peak.quantiles.tolist(),
    }


if __name__ == "__main__":
    print(run())
