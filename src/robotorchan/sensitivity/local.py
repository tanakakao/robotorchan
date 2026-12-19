"""Local and derivative-based global sensitivity in original input coordinates."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from botorch.models.model import Model
from torch import Tensor
from torch.distributions import Distribution

from robotorchan.uq import sample_inputs
from robotorchan.uq.propagation import _scalar_response


@dataclass(frozen=True)
class DGSMResult:
    """Mean squared partial derivatives over an explicitly specified input law."""

    indices: Tensor
    gradients: Tensor
    inputs: Tensor
    dims: tuple[int, ...]


def _dimensions(X: Tensor, dims: Sequence[int] | None) -> tuple[int, ...]:
    selected = tuple(range(X.shape[-1])) if dims is None else tuple(dims)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("dims must be nonempty and unique.")
    if any(not isinstance(i, int) or i < 0 or i >= X.shape[-1] for i in selected):
        raise ValueError("dims must contain valid input coordinate indices.")
    return selected


def _evaluate(model: Model | Callable[[Tensor], Tensor], X: Tensor, index: int | None) -> Tensor:
    if isinstance(model, Model):
        y = model.posterior(X.unsqueeze(-2), observation_noise=False).mean
        if y.ndim != 3 or y.shape[:2] != (len(X), 1):
            raise ValueError("Expected an unbatched pointwise posterior.")
        y = y.squeeze(-2)
    else:
        y = model(X)
    return _scalar_response(y, len(X), index)


def local_sensitivity(
    model: Model | Callable[[Tensor], Tensor],
    X: Tensor,
    *,
    dims: Sequence[int] | None = None,
    output_index: int | None = None,
    method: str = "autograd",
    step: float = 1e-4,
    batch_size: int = 256,
) -> Tensor:
    """Return partial derivatives with shape [n, len(dims)] (or [len(dims)]).

    Models must be in evaluation mode; callables must be deterministic and
    pointwise (one independent response per row). Use dims to exclude discrete
    or structural coordinates. Central differences require both perturbations
    to be in the valid domain. No clipping or implicit normalization is applied.
    Autograd requires a differentiable response connected to the input.
    """
    if not isinstance(X, Tensor) or X.ndim not in (1, 2):
        raise ValueError("Expected inputs of shape [d] or [n, d].")
    if not X.is_floating_point() or not torch.isfinite(X).all() or X.numel() == 0:
        raise ValueError("Expected nonempty finite floating-point inputs.")
    if isinstance(model, Model) and model.training:
        raise ValueError("Set the fitted model to evaluation mode before sensitivity analysis.")
    if method not in {"autograd", "finite_difference"}:
        raise ValueError("Unknown differentiation method.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if method == "finite_difference" and not 0 < step < float("inf"):
        raise ValueError("step must be finite and positive.")
    selected = _dimensions(X, dims)
    rows = X.detach().unsqueeze(0) if X.ndim == 1 else X.detach()
    gradients = []
    for chunk in rows.split(batch_size):
        if method == "autograd":
            with torch.enable_grad():
                points = chunk.clone().requires_grad_(True)
                y = _evaluate(model, points, output_index)
                if not y.requires_grad:
                    raise ValueError("Response has no gradient; use finite_difference if suitable.")
                grad = torch.autograd.grad(y.sum(), points, allow_unused=True)[0]
                if grad is None:
                    raise ValueError("Response is disconnected from inputs.")
                partial = grad[:, list(selected)]
        else:
            columns = []
            with torch.no_grad():
                for i in selected:
                    plus, minus = chunk.clone(), chunk.clone()
                    plus[:, i] += step
                    minus[:, i] -= step
                    delta = plus[:, i] - minus[:, i]
                    if (delta == 0).any():
                        raise ValueError("step is too small for input precision.")
                    yp = _evaluate(model, plus, output_index)
                    ym = _evaluate(model, minus, output_index)
                    columns.append((yp - ym) / delta)
            partial = torch.stack(columns, dim=-1)
        if not torch.isfinite(partial).all():
            raise ValueError("Sensitivity derivatives must be finite.")
        gradients.append(partial.detach())
    result = torch.cat(gradients)
    return result[0] if X.ndim == 1 else result


def dgsm(
    model: Model | Callable[[Tensor], Tensor],
    input_distribution: Distribution | Sequence[Distribution] | Tensor,
    n_samples: int = 4096,
    *,
    method: str = "qmc",
    seed: int | None = None,
    dims: Sequence[int] | None = None,
    output_index: int | None = None,
    derivative_method: str = "autograd",
    step: float = 1e-4,
    batch_size: int = 256,
) -> DGSMResult:
    """Estimate E[(partial f / partial x_i)^2] for each selected coordinate.

    Joint input distributions may be correlated. These dimensional indices
    are not Sobol indices or normalized importance weights. Explicit samples
    are equally weighted and bypass n_samples, method and seed.
    """
    X = (
        input_distribution
        if isinstance(input_distribution, Tensor)
        else sample_inputs(input_distribution, n_samples, method=method, seed=seed)
    )
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("DGSM requires inputs of shape [n >= 2, d].")
    gradients = local_sensitivity(
        model,
        X,
        dims=dims,
        output_index=output_index,
        method=derivative_method,
        step=step,
        batch_size=batch_size,
    )
    indices = gradients.square().mean(dim=0)
    if not torch.isfinite(indices).all():
        raise ValueError("DGSM indices must be finite.")
    return DGSMResult(indices=indices, gradients=gradients, inputs=X, dims=_dimensions(X, dims))
