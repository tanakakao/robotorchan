"""Shared and domain-specific residual covariance for physical adaptation."""

from collections.abc import Sequence

from gpytorch.kernels import Kernel
from torch import Tensor

from robotorchan.physics.discrepancy import ModulatedResidualKernel


def physical_domain_kernel(
    shared_kernel: Kernel,
    domain_kernels: Sequence[Kernel],
    *,
    domain_dim: int,
) -> Kernel:
    """Compose a shared residual and independent domain-specific innovations.

    Domain codes are integers 0,...,D-1 in model input coordinates.
    Supply distinct kernels whose active_dims exclude the domain code.
    All covariance terms use the same GP output units. Use fixed input
    transforms that preserve the domain code, or omit input transforms.
    The shared kernel transfers information across domains, while each
    local kernel allows departures from the common residual function.
    """
    kernels = [shared_kernel, *domain_kernels]
    if not domain_kernels or len({id(k) for k in kernels}) != len(kernels):
        raise ValueError("Expected distinct shared and local kernels.")
    count = len(domain_kernels)

    def loading(index: int):
        def weight(x: Tensor) -> Tensor:
            code = x[..., domain_dim]
            valid = (code == code.round()) & (code >= 0) & (code < count)
            if not valid.all():
                raise ValueError("Expected integer domain codes within the configured range.")
            return (code == index).to(x)

        return weight

    result = shared_kernel
    for i, kernel in enumerate(domain_kernels):
        result = result + ModulatedResidualKernel(kernel, loading(i))
    return result
