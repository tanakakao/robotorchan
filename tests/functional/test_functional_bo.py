import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.functional import (
    FunctionalBasis,
    FunctionalData,
    make_function_to_function_gp,
    make_functional_input_gp,
    make_functional_output_gp,
)
from robotorchan.objectives import CurveObjective
from robotorchan.optim import make_curve_improvement, optimize_acqf, optimize_profile_acqf


@pytest.fixture
def grid():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield torch.linspace(0, 1, 9, dtype=torch.double)


def sampler():
    return SobolQMCNormalSampler(torch.Size([64]), seed=17)


@pytest.mark.parametrize("noisy", [False, True])
def test_curve_improvement(grid, noisy):
    x = grid[:, None]

    def signal(z):
        return z * grid + z.square() * grid.square()

    y = signal(x)
    objective = CurveObjective(grid, signal(grid.new_tensor(0.42)))
    model = make_functional_output_gp(
        x, FunctionalData(grid, y), basis=FunctionalBasis.fit_fpca(grid, y, 2)
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 30}})
    acq = make_curve_improvement(model, objective, noisy=noisy, sampler=sampler())
    if noisy:
        torch.testing.assert_close(acq.X_baseline, x)
    else:
        torch.testing.assert_close(acq.best_f, objective(y).max())
    query = grid.new_tensor([[[0.41], [0.44]], [[0.38], [0.39]]], requires_grad=True)
    values = acq(query)
    assert values.shape == (2,)
    assert torch.isfinite(torch.autograd.grad(values.sum(), query)[0]).all()
    candidate, _ = optimize_acqf(
        acq, grid.new_tensor([[0], [1]]), 1, num_restarts=3, raw_samples=32
    )
    assert objective(signal(candidate)).item() > objective(y).max()
    with pytest.raises(ValueError, match="grid"):
        make_curve_improvement(model, CurveObjective(grid + 1, y[0]))
    with pytest.raises(ValueError, match="temperature"):
        make_curve_improvement(model, CurveObjective(grid, metric="peak_position"))


@pytest.mark.parametrize("curve", [False, True])
def test_joint_profile_batch(grid, curve):
    basis = FunctionalBasis.piecewise_linear(grid, grid[[0, -1]])
    design = torch.quasirandom.SobolEngine(3, scramble=True, seed=17).draw(16).double()
    s = design[:, :1]
    u = basis.inverse_transform(design[:, 1:])
    train = FunctionalData(grid, u)
    y = u + s * grid.square()
    objective = CurveObjective(grid, 0.2 + 0.5 * grid + 0.4 * grid.square())
    if curve:
        model = make_function_to_function_gp(
            train,
            FunctionalData(grid, y),
            covariates=s,
            input_basis=basis,
            output_basis=FunctionalBasis.fit_fpca(grid, y, 3),
        )
        acq = make_curve_improvement(model, objective, sampler=sampler())
    else:
        model = make_functional_input_gp(train, objective(y)[:, None], covariates=s)
        acq = qLogExpectedImprovement(model, best_f=objective(y).max(), sampler=sampler())
    result = optimize_profile_acqf(
        acq,
        grid.new_tensor([[0, 0, 0], [1, 1, 1]]),
        basis,
        q=2,
        num_restarts=3,
        raw_samples=32,
        options={"maxiter": 25},
    )
    meta = result.metadata
    assert result.candidates.shape == (2, 10)
    assert torch.pdist(result.candidates).item() > 0
    torch.testing.assert_close(
        result.candidates[:, 1:], basis.inverse_transform(meta["coefficients"])
    )
    torch.testing.assert_close(result.acquisition_value, acq(result.candidates).squeeze())


class AimHigh(AcquisitionFunction):
    def __init__(self):
        super().__init__(model=None)

    def forward(self, X):
        return -(X - 1).square().sum((-1, -2))


def test_shifted_profile_constraints(grid):
    ramp = FunctionalBasis.piecewise_linear(grid, grid[[0, -1]])
    basis = FunctionalBasis(grid, ramp.matrix, torch.full_like(grid, 0.1))
    bounds = grid.new_tensor([[0, 0], [1, 1]])
    result = optimize_profile_acqf(
        AimHigh(),
        bounds,
        basis,
        profile_bounds=grid.new_tensor([0, 0.8]),
        num_restarts=2,
        raw_samples=8,
    )
    torch.testing.assert_close(result.metadata["coefficients"], bounds[1:] * 0.7, atol=1e-5, rtol=0)
    torch.testing.assert_close(
        result.candidates, torch.full_like(grid[None], 0.8), atol=1e-5, rtol=0
    )


def test_discrete_settings(grid):
    basis = FunctionalBasis.piecewise_linear(grid, grid[[0, -1]])
    bounds = grid.new_tensor([[0, 0, 0], [3, 1, 1]])
    result = optimize_profile_acqf(
        AimHigh(), bounds, basis, categorical_values={0: [0.0, 3.0]}, num_restarts=2, raw_samples=8
    )
    assert result.metadata["settings"].item() == 0
    with pytest.raises(ValueError, match="leading"):
        optimize_profile_acqf(AimHigh(), bounds, basis, integer_dims=[1])
    with pytest.raises(NotImplementedError, match="q=1"):
        optimize_profile_acqf(AimHigh(), bounds, basis, q=2, integer_dims=[0])
    with pytest.raises(ValueError, match="ordered"):
        optimize_profile_acqf(AimHigh(), bounds, basis, profile_bounds=grid.new_tensor([1, 0]))


def test_duplicate_batch_and_infeasible_offset(grid):
    basis = FunctionalBasis.piecewise_linear(grid, grid[[0, -1]])
    bounds = grid.new_tensor([[0, 0], [1, 1]])
    with pytest.raises(RuntimeError, match="Duplicate"):
        optimize_profile_acqf(AimHigh(), bounds, basis, q=2, num_restarts=3, raw_samples=16)
    matrix = basis.matrix.clone()
    matrix[1] = 0
    fixed = FunctionalBasis(grid, matrix, torch.ones_like(grid))
    with pytest.raises(ValueError, match="Infeasible"):
        optimize_profile_acqf(AimHigh(), bounds, fixed, profile_bounds=grid.new_tensor([0, 0.8]))
