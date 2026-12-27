"""Physical curve scoring and native acquisition integration."""

import pytest
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.multi_objective.objective import GenericMCMultiOutputObjective
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition import BoTorchObjectiveBridge
from robotorchan.configuration import build_component, list_configurable_components
from robotorchan.functional import FunctionalBasis, FunctionalData, make_functional_output_gp
from robotorchan.objectives import CurveObjective


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_physical_band_and_channel_order(dtype):
    t = torch.tensor([0, 0.25, 1.5, 2], dtype=dtype)
    band = t.new_tensor([0.1, 1.8])
    area = CurveObjective(t, metric="area", band=band)
    torch.testing.assert_close(area(t[None]), t.new_tensor([(1.8**2 - 0.1**2) / 2]))
    y = torch.stack((t + 1, t + 2), -1).flatten().expand(8, 3, 2, -1)
    target = t[:, None].expand(-1, 2)
    weights = t.new_tensor([0.5, 2])
    for metric, expected in [("ise", -17.0), ("l1", -9.0), ("rmse", -4.5)]:
        score = CurveObjective(t, target, metric=metric, channel_weights=weights)(y)
        torch.testing.assert_close(score, t.new_full((8, 3, 2), expected))
    obj = CurveObjective(t, t, weights=t, metric="ise")
    torch.testing.assert_close(obj((t + 2)[None]), t.new_tensor([-8.0]))
    torch.testing.assert_close(
        CurveObjective(t, metric="roughness")((2 * t)[None]), t.new_tensor([-8.0])
    )


def test_target_units_masks_and_range():
    grid = torch.tensor([0.0, 1.0, 2.0])
    target = FunctionalData(grid, grid[None], grid_unit="s", units=("V",))
    obj = CurveObjective.from_target(target)
    assert obj.score_data(target).item() == 0
    for kw in [{"grid_unit": "ms", "units": ("V",)}, {"grid_unit": "s", "units": ("mV",)}]:
        with pytest.raises(ValueError, match="units"):
            obj.score_data(FunctionalData(grid, grid[None], **kw))
    with pytest.raises(ValueError, match="grid"):
        obj.score_data(FunctionalData(grid + 1, grid[None], grid_unit="s", units=("V",)))
    with pytest.raises(ValueError, match="complete"):
        CurveObjective.from_target(FunctionalData(grid, grid[None], mask=grid[None] > 0))
    for kwargs in [{"weights": -grid}, {"band": grid.new_tensor([-1, 1])}, {"weights": grid * 0}]:
        with pytest.raises(ValueError):
            CurveObjective(grid, grid, **kwargs)
    with pytest.raises(ValueError):
        obj(grid[None, :2])


def test_peaks_gradients_and_joint_band_event():
    t = torch.tensor([0.0, 0.5, 2.0], dtype=torch.double)
    y = t.new_tensor([[0.0, 2.0, 2.0], [1.0, 0.0, 3.0]], requires_grad=True)
    torch.testing.assert_close(CurveObjective(t, metric="peak_height")(y), t.new_tensor([2, 3]))
    torch.testing.assert_close(CurveObjective(t, metric="peak_position")(y), t.new_tensor([0.5, 2]))
    for obj in (
        CurveObjective(t, metric="peak_position", temperature=0.5),
        CurveObjective(t, t),
        CurveObjective(t, t, metric="rmse"),
        CurveObjective(t, metric="energy"),
    ):
        assert torch.autograd.gradcheck(obj, (y,))
    envelope = CurveObjective(t, metric="violation", lower=t * 0, upper=t * 0 + 2)
    torch.testing.assert_close(envelope(y), t.new_tensor([0, -0.75]))
    torch.testing.assert_close(envelope.band_residual(y), t.new_tensor([0, 1]))
    samples = t.new_tensor([[[1, 1, 1]], [[3, 3, 1]]])
    assert (envelope.band_residual(samples) <= 0).double().mean() == 0.5
    assert (samples <= 2).double().mean(0).prod() == 0.25
    with pytest.raises(ValueError):
        CurveObjective(t, metric="violation", lower=t + 1, upper=t)


def test_mc_identity_bridge_and_configuration():
    x = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    t = torch.linspace(0, 1, 11, dtype=x.dtype)
    y = x * (1 - t) + x.square() * t
    model = make_functional_output_gp(
        x, FunctionalData(t, y), basis=FunctionalBasis.piecewise_linear(t, t[[0, -1]])
    )
    target = 0.35 * (1 - t) + 0.35**2 * t
    objective = CurveObjective(t, target)
    assert "CurveObjective" in list_configurable_components("objective")
    config = {
        "version": 1,
        "kind": "objective",
        "type": "CurveObjective",
        "params": {"grid": {"$ref": "t"}, "target": {"$ref": "target"}},
    }
    configured = build_component(config, references={"t": t, "target": target})
    torch.testing.assert_close(configured(y), objective(y))
    query = x.new_tensor([[[0.33], [0.44]], [[0.55], [0.65]]], requires_grad=True)
    p = model.posterior(query)
    draws = SobolQMCNormalSampler(torch.Size([4096]), seed=13)(p)
    utilities = objective(draws)
    expected = objective(p.mean) - torch.trapezoid(p.variance, t)
    assert (expected < objective(p.mean)).all()
    torch.testing.assert_close(utilities.mean(0), expected, atol=2e-5, rtol=0.001)
    energy = CurveObjective(t, metric="energy")
    multi = GenericMCMultiOutputObjective(
        lambda samples, X=None: torch.stack((objective(samples), energy(samples)), dim=-1)
    )
    assert multi(draws, X=query).shape == (4096, 2, 2, 2)
    bridge = BoTorchObjectiveBridge(model=model, objective=objective)
    acq = qLogExpectedImprovement(
        bridge.model,
        best_f=objective(y).max(),
        objective=bridge.objective,
        sampler=SobolQMCNormalSampler(torch.Size([64]), seed=31),
    )
    value = acq(query)
    assert value.shape == (2,) and torch.isfinite(value).all()
    (grad,) = torch.autograd.grad(value.sum(), query)
    assert torch.isfinite(grad).all() and grad.norm() > 0


def test_multiple_clipped_bands_and_single_threshold():
    t = torch.tensor([0.0, 0.7, 1.0, 2.0], dtype=torch.double)
    bands = t.new_tensor([[0.1, 0.2], [0.4, 0.6], [1.0, 2.0]])
    area = CurveObjective(t, metric="area", band=bands)
    expected = ((bands[:, 1].square() - bands[:, 0].square()) / 2).sum()
    torch.testing.assert_close(area(t[None])[0], expected)
    with pytest.raises(ValueError, match="overlapping"):
        CurveObjective(t, metric="area", band=t.new_tensor([[0.0, 1.0], [0.9, 2.0]]))
    exceedance = CurveObjective(t, metric="violation", upper=torch.ones_like(t))
    torch.testing.assert_close(exceedance(t[None]), t.new_tensor([-0.5]))
    assert exceedance.band_residual(t[None]).item() == 1
    assert CurveObjective(t, metric="rmse", target=t)(t[None]).item() == 0
