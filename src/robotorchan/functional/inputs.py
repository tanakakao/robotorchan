"""Assemble functional predictors for native scalar-response GP models."""

import torch
from gpytorch.kernels import AdditiveKernel, Kernel, RBFKernel, ScaleKernel
from torch import Tensor

from robotorchan.functional.data import FunctionalData
from robotorchan.functional.kernel import FunctionalKernel
from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP


def _channels(inputs: FunctionalData | Tensor) -> Tensor:
    if isinstance(inputs, FunctionalData):
        if not inputs.mask.all():
            raise ValueError("Align incomplete profiles or estimate coefficients explicitly.")
        inputs = inputs.values
    if inputs.ndim == 2:
        inputs = inputs.unsqueeze(-1)
    if inputs.ndim != 3 or not inputs.numel() or not inputs.is_floating_point():
        raise ValueError("Expected floating profiles or coefficients [n,m,c] or [n,m].")
    if not torch.isfinite(inputs).all():
        raise ValueError("Functional predictors must be finite.")
    return inputs


def pack_functional_inputs(
    inputs: FunctionalData | Tensor, covariates: Tensor | None = None
) -> Tensor:
    """Pack [n,m,c] as [n,d+c*m], with optional [n,d] covariates first.

    For coefficients, m is the basis rank. For a single channel [n,m] suffices.
    Reuse the training node or mode order, channel order and covariate order.
    """
    profiles = _channels(inputs).transpose(-1, -2).flatten(1)
    if covariates is None:
        return profiles
    if (
        covariates.ndim != 2
        or covariates.size(0) != profiles.size(0)
        or covariates.dtype != profiles.dtype
        or covariates.device != profiles.device
        or not torch.isfinite(covariates).all()
    ):
        raise ValueError("Expected finite covariates [n,d] matching predictor dtype and device.")
    return torch.cat((covariates, profiles), -1)


def make_functional_input_gp(
    inputs: FunctionalData | Tensor,
    train_Y: Tensor,
    *,
    covariates: Tensor | None = None,
    cat_dims: list[int] | None = None,
    gram: Tensor | None = None,
    train_Yvar: Tensor | None = None,
) -> SingleTaskGP | MixedSingleTaskGP:
    """Build an unfitted native GP on curves or shared-basis coefficients.

    Pass FunctionalData for physical L2 or a coefficient tensor plus gram.
    cat_dims indexes only the covariates. Each channel has an independent
    RBF lengthscale. Continuous covariates form a separate additive ARD term.
    train_Yvar describes response noise, never input measurement uncertainty.
    """
    if isinstance(inputs, FunctionalData):
        if gram is not None:
            raise ValueError("Supply coefficients, not grid observations, with gram.")
        grid = inputs.grid
        values = inputs.values
    else:
        if gram is None:
            raise ValueError("Coefficient tensors require gram; use FunctionalData for curves.")
        grid = None
        values = inputs
    x = pack_functional_inputs(inputs, covariates)
    width = values.size(1)
    if gram is not None and (
        gram.shape != (width, width) or gram.dtype != x.dtype or gram.device != x.device
    ):
        raise ValueError("Expected a matching [rank,rank] Gram matrix.")
    for label, y in (("train_Y", train_Y), ("train_Yvar", train_Yvar)):
        if label == "train_Yvar" and y is None:
            continue
        if (
            y.shape != (x.size(0), 1)
            or y.dtype != x.dtype
            or y.device != x.device
            or not torch.isfinite(y).all()
        ):
            raise ValueError(f"{label} must be finite [n,1] with matching dtype and device.")
    if train_Yvar is not None and (train_Yvar < 0).any():
        raise ValueError("Response variance must be nonnegative.")
    d = 0 if covariates is None else covariates.size(1)
    cats = list(cat_dims or [])
    if any(type(i) is not int or not 0 <= i < d for i in cats) or len(set(cats)) != len(cats):
        raise ValueError("cat_dims must contain unique nonnegative covariate indices.")

    def continuous(batch_shape: torch.Size, ard_num_dims: int, active_dims: list[int]) -> Kernel:
        scalar = [i for i in active_dims if i < d]
        parts: list[Kernel] = []
        if scalar:
            parts.append(
                RBFKernel(batch_shape=batch_shape, ard_num_dims=len(scalar), active_dims=scalar)
            )
        for start in range(d, x.size(1), width):
            parts.append(
                FunctionalKernel(
                    grid,
                    gram=gram,
                    active_dims=list(range(start, start + width)),
                    base_kernel=RBFKernel(batch_shape=batch_shape),
                )
            )
        return parts[0] if len(parts) == 1 else AdditiveKernel(*parts)

    if cats:
        return MixedSingleTaskGP(
            x, train_Y, cat_dims=cats, train_Yvar=train_Yvar, cont_kernel_factory=continuous
        )
    kernel = continuous(torch.Size(), x.size(1), list(range(x.size(1))))
    return SingleTaskGP(x, train_Y, train_Yvar=train_Yvar, covar_module=ScaleKernel(kernel))
