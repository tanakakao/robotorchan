import math

import pytest
import torch

from robotorchan.benchmarks.inverse import unbiased_mmd_squared


def test_signed_estimate_and_cross_terms():
    x = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    y = x.new_tensor([[0.0], [0.0], [0.0]])
    assert unbiased_mmd_squared(x, x, bandwidth=1.0).item() == pytest.approx(math.exp(-0.5) - 1)
    assert unbiased_mmd_squared(x, y, bandwidth=2.0).item() == pytest.approx(0.0)
    assert unbiased_mmd_squared(y, y + 2, bandwidth=2.0).item() == pytest.approx(
        2 * (1 - math.exp(-0.5))
    )


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), True])
def test_invalid_kernel_scale(bad):
    with pytest.raises(ValueError, match="bandwidth"):
        unbiased_mmd_squared(torch.eye(2), torch.eye(2), bandwidth=bad)


@pytest.mark.parametrize(
    "bad",
    [torch.eye(2)[:1], torch.ones(2, 1), torch.eye(2).double(), torch.full((2, 2), float("nan"))],
)
def test_invalid_ensembles(bad):
    with pytest.raises(ValueError):
        unbiased_mmd_squared(torch.eye(2), bad, bandwidth=1.0)
