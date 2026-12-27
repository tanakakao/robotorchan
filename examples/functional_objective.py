"""Compare target utility, posterior risk and joint tolerance on a synthetic spectrum."""

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition import BoTorchObjectiveBridge
from robotorchan.functional import FunctionalBasis, FunctionalData, make_functional_output_gp
from robotorchan.objectives import CurveObjective


def main() -> None:
    torch.manual_seed(17)
    wavelength = torch.linspace(400, 700, 61, dtype=torch.double)
    x = torch.linspace(0, 1, 9, dtype=wavelength.dtype)[:, None]

    def spectrum(setting):
        left = torch.exp(-0.5 * ((wavelength - 480) / 25).square())
        right = torch.exp(-0.5 * ((wavelength - 620) / 35).square())
        return setting * left + (1 - setting.square()) * right

    def measured(setting):
        return FunctionalData(
            wavelength, spectrum(setting), domain="wavelength", grid_unit="nm", units=("a.u.",)
        )

    train = measured(x)
    target = measured(x.new_tensor([[0.42]]))
    basis = FunctionalBasis.fit_fpca(wavelength, train.values[..., 0], 2)
    model = make_functional_output_gp(x, train, basis=basis)
    model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
    objective = CurveObjective.from_target(target)
    envelope = CurveObjective(
        wavelength, metric="violation", lower=target.values[0] - 0.04, upper=target.values[0] + 0.04
    )
    bridge = BoTorchObjectiveBridge(model=model, objective=objective)
    query = x.new_tensor([[0.39], [0.42], [0.46]])
    posterior = model.posterior(query)
    sampler = SobolQMCNormalSampler(torch.Size([2048]), seed=17)
    draws = sampler(posterior)
    plug_in = objective(posterior.mean)
    expected = objective(draws).mean(0)
    exact = plug_in - torch.trapezoid(posterior.variance, wavelength)
    probability = (envelope.band_residual(draws) <= 0).double().mean(0)
    acq = qLogExpectedImprovement(
        bridge.model,
        best_f=objective.score_data(train).max(),
        objective=bridge.objective,
        sampler=SobolQMCNormalSampler(torch.Size([256]), seed=17),
    )
    print("Settings", query.flatten().tolist())
    print("Utility at mean", plug_in.tolist())
    print("Expected utility", expected.tolist())
    print("Largest MC error", (expected - exact).abs().max().item())
    print("Joint grid probability", probability.tolist())
    print("Log expected improvement", acq(query.unsqueeze(-2)).tolist())


if __name__ == "__main__":
    main()
