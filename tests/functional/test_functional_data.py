"""Physical grid, missingness and persistence contracts."""

import json
from io import BytesIO

import pytest
import torch

from robotorchan.functional import FunctionalData, resample_curves


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_individual_grids_and_physical_area(dtype):
    t = torch.tensor([2.0, 2.2, 5.0], dtype=dtype)
    grid = torch.linspace(2, 5, 31, dtype=dtype)
    a = FunctionalData(t, (2 * t)[None], grid_unit="s")
    b = FunctionalData(grid, (2 * grid)[None], grid_unit="s")
    torch.testing.assert_close(a.integrate(), t.new_tensor([[21.0]]))
    torch.testing.assert_close(a.integrate(), b.integrate())
    torch.testing.assert_close(resample_curves([a, b], grid), b.values.expand(2, -1, -1))
    with pytest.raises(ValueError, match="units"):
        resample_curves([a, FunctionalData(t, t[None], grid_unit="ms")], grid)


def test_refinement():
    errors = []
    for n in (9, 17, 33):
        t = torch.linspace(0, 1, n, dtype=torch.double)
        errors.append(abs(FunctionalData(t, t.square()[None]).integrate().item() - 1 / 3))
    assert errors[0] / errors[1] == pytest.approx(4)
    assert errors[1] / errors[2] == pytest.approx(4)


def test_masked_multichannel_round_trip():
    t = torch.tensor([0.0, 1.0, 3.0], dtype=torch.double)
    y = torch.tensor(
        [[[0.0, 1.0], [torch.nan, 4.0], [6.0, 5.0]]], dtype=t.dtype, requires_grad=True
    )
    data = FunctionalData(
        t,
        y,
        torch.isfinite(y),
        torch.ones_like(y),
        channels=("a", "b"),
        units=("m", "K"),
        source="lot1",
    )
    with pytest.raises(ValueError, match="Missing"):
        data.integrate()
    z = data.interpolate(t)
    torch.testing.assert_close(z[0, 1], t.new_tensor([2.0, 4.0]))
    z.sum().backward()
    torch.testing.assert_close(y.grad[0, :, 0], t.new_tensor([5 / 3, 0, 4 / 3]))
    stream = BytesIO()
    torch.save(data.state_dict(), stream)
    stream.seek(0)
    saved = torch.load(stream, weights_only=True)
    restored = FunctionalData.from_state_dict(saved)
    result = restored.state_dict()
    for key, value in data.state_dict().items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(result[key], value, equal_nan=True)
        else:
            assert result[key] == value
    assert json.loads(json.dumps(restored.descriptor()))["observed"] == 5
    with pytest.raises(ValueError, match="schema"):
        FunctionalData.from_state_dict({**saved, "version": 2})


@pytest.mark.parametrize(
    "nodes", [[0.0, 0.0], [1.0, 0.0], [0.0, torch.inf], [torch.nan, 1.0], [0.0]]
)
def test_invalid_coordinates(nodes):
    grid = torch.tensor(nodes)
    with pytest.raises(ValueError):
        FunctionalData(grid, grid[None])


def test_support_and_validation():
    t = torch.arange(3, dtype=torch.double)
    y = t[None]
    for mask, reason in [
        ([False, True, True], "Extrapolation"),
        ([False, True, False], "two observed"),
    ]:
        with pytest.raises(ValueError, match=reason):
            FunctionalData(t, y, torch.tensor([mask])).interpolate(t)
    for bad in (y[:, :2], y[:, None, :], y.float(), y + torch.nan):
        with pytest.raises(ValueError):
            FunctionalData(t, bad)
    for kwargs in (
        {"mask": y},
        {"noise_variance": y - 1},
        {"noise_variance": y + torch.inf},
        {"units": ("a", "b")},
    ):
        with pytest.raises(ValueError):
            FunctionalData(t, y, **kwargs)
