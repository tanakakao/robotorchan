"""Design a bounded ramp, then trade off curve fidelity against response energy."""

import torch
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated

from robotorchan.functional import FunctionalBasis, FunctionalData, make_function_to_function_gp
from robotorchan.objectives import CurveMultiObjective, CurveObjective
from robotorchan.optim import optimize_profile_acqf


def run():
    t = torch.tensor([0, 0.1, 0.25, 0.5, 0.75, 1], dtype=torch.double)
    basis = FunctionalBasis.piecewise_linear(t, t[[0, 3, -1]])

    def measure(u):
        return 0.8 * u + 0.2 * u.mean(-1, keepdim=True)

    def feasible_utilities(curves):
        return objective(curves)[band.band_residual(curves) <= 0]

    # Dimensionless triangular inputs with both endpoints fixed.
    controls = t.new_tensor([[0, h, 0] for h in (0.1, 0.28, 0.56, 0.78, 0.9)])
    x = basis.inverse_transform(controls)
    y = measure(x)
    model = make_function_to_function_gp(
        FunctionalData(t, x),
        FunctionalData(t, y),
        input_basis=basis,
        output_basis=FunctionalBasis.fit_fpca(t, y, 1),
    )
    model.fit(optimizer_kwargs={"options": {"maxiter": 30}})
    target = measure(basis.inverse_transform(t.new_tensor([[0, 0.8, 0]])))[0]
    objective = CurveMultiObjective(CurveObjective(t, target), CurveObjective(t, metric="energy"))
    band = CurveObjective(t, metric="violation", upper=torch.full_like(t, 0.72))
    reference = t.new_tensor([-0.35, -0.35])
    acq = qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=reference,
        X_baseline=x,
        objective=objective,
        constraints=[band.band_residual],
        sampler=SobolQMCNormalSampler(torch.Size([32]), seed=17),
        cache_root=False,
        prune_baseline=False,
    )
    result = optimize_profile_acqf(
        acq,
        t.new_tensor([[0, 0, 0], [1, 1, 1]]),
        basis,
        profile_bounds=t.new_tensor([0, 1]),
        slope_bounds=t.new_tensor([-1.8, 1.8]),
        integral_bounds=t.new_tensor([0.05, 0.45]),
        fixed_endpoints=(0.0, 0.0),
        num_restarts=3,
        raw_samples=16,
        options={"maxiter": 25},
    )
    candidate = result.candidates
    with torch.no_grad():
        sampler = SobolQMCNormalSampler(torch.Size([512]), seed=23)
        draws = sampler(model.posterior(candidate))
        risk = band.band_chance_residual(draws, max_probability=0.05)
    if (risk > 0).any():
        raise RuntimeError("Candidate failed the posterior band check.")
    observed = measure(candidate)
    feasible = feasible_utilities(torch.cat([y, observed]))
    front = feasible[is_non_dominated(feasible)]
    hv = Hypervolume(reference)
    return {
        "profile": candidate,
        "violation_probability": risk + 0.05,
        "measured_feasible": bool((band.band_residual(observed) <= 0).all()),
        "pareto": front,
        "initial_hv": hv.compute(feasible_utilities(y)),
        "final_hv": hv.compute(front),
    }


if __name__ == "__main__":
    torch.manual_seed(17)
    print(run())
