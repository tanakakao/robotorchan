"""Align two irregular measurements and integrate on a common physical grid."""

import torch

from robotorchan.functional import FunctionalData, resample_curves


def main() -> None:
    times = torch.tensor([0.0, 0.5, 2.0], dtype=torch.double)
    first = FunctionalData(
        times,
        torch.tensor([[1.0, torch.nan, 5.0]], dtype=times.dtype),
        mask=torch.tensor([[True, False, True]]),
        grid_unit="s",
        units=("V",),
    )
    other = times.new_tensor([0.0, 0.2, 1.0, 2.0])
    second = FunctionalData(other, 2 * other[None], grid_unit="s", units=("V",))
    common = torch.linspace(0, 2, 9, dtype=times.dtype)
    estimates = resample_curves([first, second], common)
    aligned = FunctionalData(common, estimates, grid_unit="s", units=("V",), source="linear")
    print("Area (V s)", aligned.integrate().flatten().tolist())


if __name__ == "__main__":
    main()
