import torch
from botorch.models import SingleTaskGP
from gpytorch.kernels import RBFKernel

from robotorchan.physics import physical_domain_kernel, sequential_discrepancy_update


def test_domain_covariance_and_sequential_adaptation():
    x = torch.tensor([[0.2, 0.0], [0.2, 1.0]], dtype=torch.double)
    kernel = physical_domain_kernel(
        RBFKernel(active_dims=(0,)),
        [RBFKernel(active_dims=(0,)), RBFKernel(active_dims=(0,))],
        domain_dim=1,
    ).to(x)
    expected = x.new_tensor([[2.0, 1.0], [1.0, 2.0]])
    torch.testing.assert_close(kernel(x).to_dense(), expected)
    torch.testing.assert_close(kernel(x, diag=True), expected.diagonal())
    model = SingleTaskGP(
        x[:1], x.new_tensor([[1.0]]), covar_module=kernel, outcome_transform=None
    )

    def baseline(inputs):
        return 2 * inputs[:, 0]

    target = x[1:].repeat(2, 1)
    observations = x.new_tensor([[2.4], [float("nan")]])
    result = sequential_discrepancy_update(model, target, observations, baseline)
    assert result.mean[1, 0] > result.mean[0, 0]
    assert result.variance[1, 0] < result.variance[0, 0]
    assert model.train_inputs[0].shape[-2] == 1
