"""Compare one-mode reconstruction on a grid concentrated near zero."""

import torch

from robotorchan.functional import FunctionalBasis
from robotorchan.reduction import OutputPCAReducer


def main() -> None:
    grid = torch.linspace(0, 1, 41, dtype=torch.double).square()
    train = 2 + torch.stack((grid, -grid, grid.square(), -grid.square()))
    test = 2 + torch.stack((grid + grid.square(), grid - grid.square()))
    pca = OutputPCAReducer(1).fit(train)
    fpca = FunctionalBasis.fit_fpca(grid, train, n_components=1)
    spline = FunctionalBasis.bspline(grid, grid[::10])
    for label, model in [("PCA", pca), ("FPCA", fpca), ("Cubic spline", spline)]:
        scores = model.transform(test)
        restored = model.inverse_transform(scores)
        loss = torch.trapezoid((test - restored).square(), grid).mean()
        print(f"{label}: {scores.size(-1)} coefficients, mean integrated squared error {loss:.6g}")


if __name__ == "__main__":
    main()
