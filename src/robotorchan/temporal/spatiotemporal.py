"""Native GPyTorch space-time covariance composition."""

from typing import Literal

from gpytorch.kernels import Kernel, MaternKernel, RBFKernel, ScaleKernel

from robotorchan.temporal.kernels import TemporalKernelKind, make_temporal_kernel


def make_spatiotemporal_kernel(
    *,
    time_dim: int,
    spatial_dims: tuple[int, ...],
    temporal_kind: TemporalKernelKind = "matern",
    spatial_kind: Literal["matern", "rbf"] = "matern",
    composition: Literal["product", "sum", "sum_product"] = "product",
    temporal_lengthscale: float | None = None,
    temporal_period: float | None = None,
    spatial_nu: float = 2.5,
) -> Kernel:
    """Compose native kernels on disjoint time and spatial coordinates.

    Product gives a separable covariance; sum gives additive effects.
    Sum-product includes main effects and a separate interaction with
    independent hyperparameters. Spatial lengthscales are ARD.
    """
    if (
        type(time_dim) is not int
        or time_dim < 0
        or not spatial_dims
        or any(type(d) is not int or d < 0 for d in spatial_dims)
        or len(set(spatial_dims)) != len(spatial_dims)
        or time_dim in spatial_dims
    ):
        raise ValueError("time and spatial columns must be distinct nonnegative indices")
    if spatial_kind not in ("matern", "rbf"):
        raise ValueError("unknown spatial kernel")
    if composition not in ("product", "sum", "sum_product"):
        raise ValueError("unknown space-time composition")

    def time_kernel() -> Kernel:
        return make_temporal_kernel(
            temporal_kind,
            time_dim=time_dim,
            lengthscale=temporal_lengthscale,
            period_length=temporal_period,
        )

    def space_kernel() -> Kernel:
        kwargs = {"active_dims": spatial_dims, "ard_num_dims": len(spatial_dims)}
        if spatial_kind == "matern":
            base = MaternKernel(nu=spatial_nu, **kwargs)
        else:
            base = RBFKernel(**kwargs)
        return ScaleKernel(base)

    if composition == "product":
        return time_kernel() * space_kernel()
    if composition == "sum":
        return time_kernel() + space_kernel()
    return time_kernel() + space_kernel() + time_kernel() * space_kernel()
