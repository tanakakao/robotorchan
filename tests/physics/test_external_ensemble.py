import pytest
import torch

from robotorchan.physics.external_ensemble import ExternalPhysicsEnsemble


def members(x):
    y = x[..., :1]
    return torch.stack((y, 2 * y, 3 * y), dim=-3)


def test_external_ensemble_joint_predictions_and_gradients():
    model = ExternalPhysicsEnsemble(members)
    x = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]], requires_grad=True)
    posterior = model.posterior(x)
    torch.testing.assert_close(posterior.mean, 2 * x)
    torch.testing.assert_close(posterior.variance, x.square())
    posterior.mean.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2))
    torch.testing.assert_close(model.posterior(x).values, posterior.values)


def test_external_ensemble_output_selection():
    model = ExternalPhysicsEnsemble(
        lambda x: torch.cat((members(x), -members(x)), dim=-1), num_outputs=2
    )
    x = torch.ones(2, 1, dtype=torch.double)
    torch.testing.assert_close(model.posterior(x, output_indices=[1]).mean, -2 * x)


def test_external_ensemble_rejects_invalid_predictions():
    x = torch.ones(2, 1)
    model = ExternalPhysicsEnsemble(lambda x: x.unsqueeze(-3))
    with pytest.raises(ValueError, match="ensemble values"):
        model.posterior(x)
    with pytest.raises(NotImplementedError, match="latent"):
        ExternalPhysicsEnsemble(members).posterior(x, observation_noise=True)
