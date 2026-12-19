import pytest
import torch
from botorch.models import SingleTaskGP
from botorch.models.gp_regression_fidelity import SingleTaskMultiFidelityGP
from botorch.models.gp_regression_mixed import MixedSingleTaskGP
from gpytorch.means import LinearMean

from robotorchan.sensitivity import dgsm
from robotorchan.uq import assemble_inputs, propagate_uncertainty


def test_coordinate_assembly_and_derivatives():
    x = torch.linspace(0, 1, 16, dtype=torch.double).unsqueeze(-1)
    full = assemble_inputs(x, fixed={0: 2, 2: 1}, variable_dims=[1])
    assert (full[:, 0] == 2).all()
    assert (full[:, 2] == 1).all()
    result = dgsm(lambda z: z[:, 0] + 3 * z[:, 1] + z[:, 2], full, dims=[1])
    torch.testing.assert_close(result.indices, x.new_tensor([9.0]))
    with pytest.raises(ValueError, match="partition"):
        assemble_inputs(x, fixed={1: 0}, variable_dims=[1])


@pytest.mark.parametrize("kind", ["mixed", "fidelity", "physical_mean", "multioutput"])
def test_native_structured_model_propagation(kind):
    x = torch.linspace(0, 1, 12, dtype=torch.double)
    coordinate = (torch.arange(12) % 2).to(x)
    train = torch.stack((x, coordinate), dim=-1)
    y = (x.sin() + coordinate).unsqueeze(-1)
    if kind == "mixed":
        model = MixedSingleTaskGP(train, y, cat_dims=[1])
    elif kind == "fidelity":
        model = SingleTaskMultiFidelityGP(train, y, data_fidelities=[1])
    elif kind == "physical_mean":
        model = SingleTaskGP(train, y, mean_module=LinearMean(2))
    else:
        model = SingleTaskGP(train, torch.cat((y, 2 * y), dim=-1))
    model.eval()
    scenarios = assemble_inputs(x[:, None], fixed={1: 1}, variable_dims=[0])
    index = 1 if kind == "multioutput" else None
    result = propagate_uncertainty(
        model, scenarios, output_index=index, include_model_uncertainty=True
    )
    with torch.no_grad():
        posterior = model.posterior(scenarios)
        mean = posterior.mean[:, index or 0]
        variance = posterior.variance[:, index or 0]
    torch.testing.assert_close(result.mean, mean.mean())
    torch.testing.assert_close(result.input_variance, mean.var(unbiased=False))
    torch.testing.assert_close(result.conditional_variance, variance.mean())
    assert (result.inputs[:, 1] == 1).all()


def test_explicit_mixed_scenarios_and_time_slice():
    x = torch.linspace(0, 1, 8, dtype=torch.double)
    samples = torch.stack((x, (torch.arange(8) % 2).to(x)), dim=-1)
    full = assemble_inputs(samples, fixed={1: 5}, variable_dims=[0, 2])
    result = propagate_uncertainty(lambda z: z[:, 0] + z[:, 1] + z[:, 2], full)
    torch.testing.assert_close(result.mean, x.new_tensor(6.0))
