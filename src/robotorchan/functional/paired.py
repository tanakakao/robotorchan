"""Function-to-function regression with independent input and response grids."""

from collections.abc import Sequence

import torch
from gpytorch.kernels import AdditiveKernel, RBFKernel, ScaleKernel
from gpytorch.means import Mean
from torch import Tensor

from robotorchan.functional.basis import FunctionalBasis
from robotorchan.functional.data import FunctionalData
from robotorchan.functional.inputs import pack_functional_inputs
from robotorchan.functional.kernel import FunctionalKernel
from robotorchan.functional.outputs import make_functional_output_gp
from robotorchan.models.high_dimensional.reduced.base import ReducedGP
from robotorchan.models.standard.single_task import SingleTaskGP


class _ProjectedKernel(FunctionalKernel):
    """Isotropic RBF on the physical projection into a fixed input span."""

    def __init__(self, basis: FunctionalBasis, **kwargs) -> None:
        super().__init__(basis.grid, **kwargs)
        weighted = self.value_scale[:, None] * basis.matrix.detach()
        if torch.linalg.matrix_rank(weighted) < weighted.size(1):
            raise ValueError("Input basis must have full column rank.")
        # Q spans sqrt(W) B. Euclidean distances after projection equal
        # coefficient distances under B.T W B, even for nonorthogonal B.
        self.register_buffer("directions", torch.linalg.qr(weighted, mode="reduced").Q)

    def features(self, x: Tensor) -> Tensor:
        return super().features(x) @ self.directions


def make_function_to_function_gp(
    inputs: FunctionalData,
    outputs: FunctionalData | Sequence[FunctionalData],
    *,
    covariates: Tensor | None = None,
    input_basis: FunctionalBasis | None = None,
    output_basis: FunctionalBasis | None = None,
    channel: int | None = None,
    mean_module: Mean | None = None,
) -> SingleTaskGP | ReducedGP:
    """Build a native GP for paired profiles and optional continuous settings.

    Supply complete input curves. Each input channel uses its own lengthscale.
    A fixed input basis restricts distances to its span. Always query with
    pack_functional_inputs on the original input grid, even when projected.

    With output_basis, call model.posterior for complete fixed-grid responses.
    Otherwise use coordinate_posterior for arbitrary response coordinates.
    In coordinate mode a physical mean sees [settings, profiles, coordinate].
    """
    x = pack_functional_inputs(inputs, covariates)
    grid = inputs.grid
    if input_basis is not None and (
        input_basis.grid.device != grid.device
        or input_basis.grid.dtype != grid.dtype
        or not torch.equal(input_basis.grid, grid)
    ):
        raise ValueError("Input basis must match the input grid.")
    d = 0 if covariates is None else covariates.size(-1)
    width = grid.numel()
    rank = 1 if output_basis is None else output_basis.matrix.size(1)
    batch = torch.Size([rank]) if rank > 1 else torch.Size()
    parts = []
    if d:
        parts.append(RBFKernel(active_dims=list(range(d)), ard_num_dims=d, batch_shape=batch))
    for start in range(d, x.size(-1), width):
        dims = list(range(start, start + width))
        base = RBFKernel(batch_shape=batch)
        if input_basis is None:
            term = FunctionalKernel(grid, active_dims=dims, base_kernel=base)
        else:
            term = _ProjectedKernel(input_basis, active_dims=dims, base_kernel=base)
        parts.append(term)
    kernel = AdditiveKernel(*parts) if len(parts) > 1 else parts[0]
    if output_basis is None:
        # Coordinate expansion appends t after the packed input columns.
        kernel = kernel * RBFKernel(active_dims=[x.size(-1)])
    return make_functional_output_gp(
        x,
        outputs,
        basis=output_basis,
        channel=channel,
        mean_module=mean_module,
        covar_module=ScaleKernel(kernel, batch_shape=batch),
    )
