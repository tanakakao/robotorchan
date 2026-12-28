"""Closed-loop target matching and joint search over a setting and ramp."""

import torch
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


def sampler():
    return SobolQMCNormalSampler(torch.Size([128]), seed=17)


def target_search():
    t = torch.linspace(0, 1, 25, dtype=torch.double)

    def measure(x):
        return x * torch.sin(torch.pi * t) + x.square() * torch.cos(2 * torch.pi * t)

    x = torch.linspace(0, 1, 7, dtype=t.dtype)[:, None]
    y = measure(x)
    objective = CurveObjective(t, measure(t.new_tensor(0.42)))
    errors = [-objective(y).max().item()]
    for _ in range(3):
        model = make_functional_output_gp(
            x, FunctionalData(t, y), basis=FunctionalBasis.fit_fpca(t, y, 2)
        )
        model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
        candidate, _ = optimize_acqf(
            make_curve_improvement(model, objective, sampler=sampler()),
            bounds=t.new_tensor([[0], [1]]),
            q=1,
            num_restarts=4,
            raw_samples=64,
        )
        x = torch.cat([x, candidate])
        y = torch.cat([y, measure(candidate)])
        errors.append(-objective(y).max().item())
    return errors


def ramp_search():
    u = torch.linspace(0, 1, 9, dtype=torch.double)
    t = torch.linspace(0, 1, 25, dtype=u.dtype)
    basis = FunctionalBasis.piecewise_linear(u, u[[0, -1]])
    controls = torch.quasirandom.SobolEngine(3, scramble=True, seed=17).draw(18).double()
    s = controls[:, :1]
    profiles = basis.inverse_transform(controls[:, 1:])

    def measure(initial, ramp):
        # First-order thermal response with time constant 0.25.
        start = ramp[..., :1]
        slope = ramp[..., -1:] - start
        return start + slope * (t - 0.25) + (initial - start + 0.25 * slope) * torch.exp(-4 * t)

    y = measure(s, profiles)
    objective = CurveObjective(t, measure(u.new_tensor([0.3]), u.new_tensor([0.8, 0.45])))
    bounds = u.new_tensor([[0, 0, 0], [1, 1, 1]])
    for response in ("scalar", "curve"):
        settings, ramps, observations = s, profiles, y
        for step in range(2):
            data = FunctionalData(u, ramps)
            scores = objective(observations)
            if response == "scalar":
                model = make_functional_input_gp(data, scores[:, None], covariates=settings)
            else:
                model = make_function_to_function_gp(
                    data,
                    FunctionalData(t, observations),
                    covariates=settings,
                    input_basis=basis,
                    output_basis=FunctionalBasis.fit_fpca(t, observations, 3),
                )
            model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
            if response == "scalar":
                acq = qLogExpectedImprovement(model, best_f=scores.max(), sampler=sampler())
            else:
                acq = make_curve_improvement(model, objective, sampler=sampler())
            result = optimize_profile_acqf(acq, bounds, basis, q=2, num_restarts=4, raw_samples=64)
            batch = result.metadata
            observed = measure(batch["settings"], batch["profiles"])
            settings = torch.cat([settings, batch["settings"]])
            ramps = torch.cat([ramps, batch["profiles"]])
            observations = torch.cat([observations, observed])
            print(response, step + 1, "initial temperatures", batch["settings"].flatten().tolist())
            print("Ramp endpoints", batch["coefficients"].tolist())
            print("Measured integrated errors", (-objective(observed)).tolist())
            print("Best so far", -objective(observations).max().item())


if __name__ == "__main__":
    torch.manual_seed(17)
    print("Best measured integrated error", target_search())
    ramp_search()
