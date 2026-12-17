"""Focused binary joint-label qBALD contracts."""

from unittest.mock import patch

import pytest
import torch

from robotorchan.acquisition import qBALD
from robotorchan.acquisition.active_learning.classification import _joint_label_probabilities
from robotorchan.acquisition.registry import get_acquisition_registry_entry
from robotorchan.models.classification import BinarySingleTaskGPClassifier


@pytest.mark.parametrize("q", [1, 2, 4])
def test_qbald_matches_exact_joint_label_information(q: int) -> None:
    train_x = torch.tensor([[0.0], [0.3], [0.7], [1.0]], dtype=torch.double)
    train_y = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.double)
    model = BinarySingleTaskGPClassifier(train_x, train_y, inducing_points=4)
    X = torch.linspace(0.1, 0.9, q, dtype=torch.double).reshape(1, q, 1)
    positive = torch.tensor([0.2, 0.8], dtype=torch.double).reshape(2, 1, 1)
    probabilities = torch.stack([(1 - positive).expand(2, 1, q), positive.expand(2, 1, q)], dim=-1)
    with patch.object(model, "sample_class_probabilities", return_value=probabilities):
        value = qBALD(model, num_samples=2)(X)
    labels = torch.cartesian_prod(*[torch.arange(2) for _ in range(q)]).reshape(-1, q)
    joint = torch.where(
        labels == 1,
        probabilities[..., 1].unsqueeze(-2),
        probabilities[..., 0].unsqueeze(-2),
    ).prod(dim=-1)
    marginal = joint.mean(dim=0)
    expected = -torch.special.xlogy(marginal, marginal).sum(dim=-1) + torch.special.xlogy(
        joint, joint
    ).sum(dim=-1).mean(dim=0)
    assert value.shape == torch.Size([1])
    torch.testing.assert_close(value, expected)
    assert get_acquisition_registry_entry("qBALD").capabilities.max_q == 8


def test_qbald_rejects_exponential_batch_size() -> None:
    train_x = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    train_y = torch.tensor([0.0, 1.0], dtype=torch.double)
    model = BinarySingleTaskGPClassifier(train_x, train_y, inducing_points=2)
    with pytest.raises(ValueError, match="1 <= q <= 8"):
        qBALD(model)(torch.zeros(1, 9, 1, dtype=torch.double))


def test_qbald_saturated_joint_probabilities_have_finite_gradient():
    x = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    model = BinarySingleTaskGPClassifier(x, x[:, 0], inducing_points=2)
    candidate = x.reshape(1, 2, 1).clone().requires_grad_()

    def sample(X, **kwargs):
        positive = torch.stack((X[..., 0], 1.0 - X[..., 0]))
        return torch.stack((1.0 - positive, positive), dim=-1)

    with patch.object(model, "sample_class_probabilities", side_effect=sample):
        value = qBALD(model, num_samples=2)(candidate)
    torch.testing.assert_close(value, candidate.new_tensor([0.6931471805599453]))
    gradient = torch.autograd.grad(value.sum(), candidate)[0]
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("q,classes", [(1, 2), (8, 2), (4, 3), (4, 4)])
def test_joint_label_product_matches_enumeration_and_gradients(dtype, q, classes):
    generator = torch.Generator().manual_seed(17)
    logits = torch.randn(3, 2, 4, q, classes, generator=generator, dtype=dtype)
    probabilities = logits.softmax(-1).requires_grad_()
    actual = _joint_label_probabilities(probabilities)
    labels = torch.cartesian_prod(*[torch.arange(classes) for _ in range(q)]).reshape(-1, q)
    # Independent reference enumerates each joint event using original coordinates.
    expected = torch.stack(
        [
            torch.stack(
                [probabilities[..., i, label] for i, label in enumerate(event)], dim=-1
            ).prod(-1)
            for event in labels.tolist()
        ],
        dim=-1,
    )
    assert actual.shape == (3, 2, 4, classes**q)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(dim=-1), torch.ones_like(actual[..., 0]))
    weights = torch.randn(actual.shape, generator=generator, dtype=dtype)
    grad = torch.autograd.grad((actual * weights).sum(), probabilities, retain_graph=True)[0]
    ref_grad = torch.autograd.grad((expected * weights).sum(), probabilities)[0]
    torch.testing.assert_close(grad, ref_grad, atol=1e-6, rtol=1e-5)
