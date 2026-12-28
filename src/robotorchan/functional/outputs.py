"""Functional responses via observed coordinate rows or a fixed output basis."""

from collections.abc import Iterator, Sequence

import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.utils.types import DEFAULT
from gpytorch.distributions import MultitaskMultivariateNormal
from gpytorch.kernels import Kernel
from gpytorch.means import Mean
from torch import Tensor

from robotorchan.functional.basis import FunctionalBasis
from robotorchan.functional.data import FunctionalData
from robotorchan.functional.uncertainty import check_curve_covariance_size
from robotorchan.models.high_dimensional.reduced.base import ReducedGP
from robotorchan.models.standard.multi_fidelity import SingleTaskMultiFidelityGP
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.models.standard.variational import SingleTaskVariationalGP
from robotorchan.reduction.base import OutputReducer
from robotorchan.reduction.output import LinearOutputPosterior


class _BasisReducer(OutputReducer):
    """Fixed decoder for the independent coefficient outputs of ReducedGP."""

    def __init__(self, basis: FunctionalBasis) -> None:
        super().__init__()
        for name, value in basis.state_dict().items():
            self.register_buffer(name, value)

    def _fit_2d(self, X: Tensor, Y: Tensor | None) -> int:
        if X.size(-1) != self.grid.numel():
            raise ValueError("Basis width does not match observations.")
        return self.matrix.size(1)

    def _transform_2d(self, X: Tensor) -> Tensor:
        return FunctionalBasis(self.grid, self.matrix, self.mean).transform(X)

    def _inverse_transform_2d(self, Y: Tensor) -> Tensor:
        return self.mean + Y @ self.matrix.T

    def restore_posterior(self, posterior: GPyTorchPosterior) -> LinearOutputPosterior:
        return LinearOutputPosterior(posterior, self, self.matrix.T)


def _validate_design(x: Tensor, grid: Tensor) -> None:
    if (
        x.ndim < 2
        or not x.numel()
        or x.dtype != grid.dtype
        or x.device != grid.device
        or not x.is_floating_point()
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected finite designs matching grid dtype and device.")


def _rows(x: Tensor, grid: Tensor) -> Tensor:
    """Cartesian product in design-major order, keeping leading batches."""
    designs = x.unsqueeze(-2).expand(*x.shape[:-1], grid.numel(), x.size(-1))
    nodes = grid.expand(*designs.shape[:-1]).unsqueeze(-1)
    return torch.cat((designs, nodes), dim=-1)


def make_functional_output_gp(
    train_X: Tensor,
    outputs: FunctionalData | Sequence[FunctionalData],
    *,
    basis: FunctionalBasis | None = None,
    channel: int | None = None,
    data_fidelity: int | None = None,
    inducing_points: Tensor | int | None = None,
    mean_module: Mean | None = None,
    covar_module: Kernel | None = None,
) -> SingleTaskGP | SingleTaskMultiFidelityGP | SingleTaskVariationalGP | ReducedGP:
    """Build an unfitted GP for one response channel.

    Without a basis, each observed value becomes one (design, coordinate) row.
    Sequence entries may use different grids and correspond to consecutive
    design rows. With a basis, pass one complete aligned batch.
    Select a channel explicitly for multi-channel responses. A custom kernel
    sees the appended coordinate only in coordinate mode. A supplied mean
    consumes [design, coordinate] and returns the physical response. This
    disables automatic outcome standardization to preserve physical units.
    data_fidelity selects a normalized design column in [0,1] before the
    response coordinate is appended. The target fidelity is 1.
    Set inducing_points to a count or [r,d+1] augmented rows for a
    variational coordinate model with learned noise in response units.
    """
    blocks = [outputs] if isinstance(outputs, FunctionalData) else list(outputs)
    if not blocks or train_X.ndim != 2 or sum(b.values.size(0) for b in blocks) != len(train_X):
        raise ValueError("Provide one curve per training design.")
    first = blocks[0]
    if channel is None:
        if first.values.size(-1) != 1:
            raise ValueError("Select a channel for multi-channel responses.")
        channel = 0
    if type(channel) is not int or not 0 <= channel < first.values.size(-1):
        raise ValueError("Invalid response channel.")
    if inducing_points is not None and (
        basis is not None or data_fidelity is not None or first.noise_variance is not None
    ):
        raise ValueError("Variational coordinates require learned noise, no basis or fidelity.")
    if data_fidelity is not None:
        if basis is not None or covar_module is not None:
            raise ValueError(
                "Data fidelity requires coordinate mode and the native fidelity kernel."
            )
        if type(data_fidelity) is not int or not 0 <= data_fidelity < train_X.size(-1):
            raise ValueError("Expected a data fidelity column in the original design.")
        f = train_X[:, data_fidelity]
        if ((f < 0) | (f > 1)).any():
            raise ValueError("Data fidelity must lie in [0,1].")
    if basis is not None:
        if mean_module is not None:
            raise ValueError("A physical mean requires coordinate mode.")
        _validate_design(train_X, first.grid)
        if (
            len(blocks) != 1
            or basis.grid.device != first.grid.device
            or not torch.equal(basis.grid, first.grid)
            or basis.grid.dtype != first.grid.dtype
        ):
            raise ValueError("Basis prediction requires a single matching grid.")
        if not first.mask[..., channel].all() or first.noise_variance is not None:
            raise ValueError("Use coordinate mode for missing values or explicit noise.")
        return ReducedGP(
            train_X,
            first.values[..., channel],
            output_reducer=_BasisReducer(basis),
            covar_module=covar_module,
        )

    rows, targets, variances = [], [], []
    start = 0
    for block in blocks:
        stop = start + block.values.size(0)
        x = train_X[start:stop]
        _validate_design(x, block.grid)
        if (block.domain, block.grid_unit, block.channels, block.units, block.values.size(-1)) != (
            first.domain,
            first.grid_unit,
            first.channels,
            first.units,
            first.values.size(-1),
        ):
            raise ValueError("Incompatible coordinate or channel metadata.")
        if (block.noise_variance is None) != (first.noise_variance is None):
            raise ValueError("Supply noise variance for all blocks or none.")
        mask = block.mask[..., channel]
        if not mask.any(-1).all():
            raise ValueError("Each design needs an observed value in the selected channel.")
        rows.append(_rows(x, block.grid)[mask])
        targets.append(block.values[..., channel][mask].unsqueeze(-1))
        if block.noise_variance is not None:
            variances.append(block.noise_variance[..., channel][mask].unsqueeze(-1))
        start = stop
    if inducing_points is not None:
        observed = torch.cat(rows)
        if isinstance(inducing_points, Tensor):
            _validate_design(inducing_points, first.grid)
            if inducing_points.ndim != 2 or inducing_points.size(-1) != observed.size(-1):
                raise ValueError("Expected inducing points [r,d+1] including the coordinate.")
        elif type(inducing_points) is not int or not 1 <= inducing_points <= len(observed):
            raise ValueError("Expected a positive inducing count up to the observed row count.")
        return SingleTaskVariationalGP(
            observed,
            torch.cat(targets),
            inducing_points=inducing_points,
            mean_module=mean_module,
            covar_module=covar_module,
        )
    if data_fidelity is not None:
        return SingleTaskMultiFidelityGP(
            torch.cat(rows),
            torch.cat(targets),
            train_Yvar=torch.cat(variances) if variances else None,
            data_fidelities=[data_fidelity],
            mean_module=mean_module,
            outcome_transform=None if mean_module is not None else DEFAULT,
        )
    return SingleTaskGP(
        torch.cat(rows),
        torch.cat(targets),
        train_Yvar=torch.cat(variances) if variances else None,
        mean_module=mean_module,
        outcome_transform=None if mean_module is not None else DEFAULT,
        covar_module=covar_module,
    )


def coordinate_posterior(
    model: SingleTaskGP | SingleTaskMultiFidelityGP | SingleTaskVariationalGP,
    X: Tensor,
    grid: Tensor,
    *,
    allow_extrapolation: bool = False,
    max_covariance_bytes: int | None = None,
) -> GPyTorchPosterior:
    """Query a scalar coordinate GP jointly at [...,q,d] designs and k nodes.

    Returns latent means and variances [...,q,k] and joint draws [S,...,q,k].
    Query order is preserved. Extrapolation beyond global node bounds is opt-in.
    """
    _validate_design(X, grid)
    if grid.ndim != 1 or not grid.numel() or not torch.isfinite(grid).all():
        raise ValueError("Provide finite query coordinates [k].")
    if model.num_outputs != 1 or X.size(-1) + 1 != model.raw_train_X.size(-1):
        raise ValueError("Expected a scalar GP on design and coordinate columns.")
    nodes = model.raw_train_X[:, -1]
    if not allow_extrapolation and (grid.min() < nodes.min() or grid.max() > nodes.max()):
        raise ValueError("Query outside observed coordinate range.")
    check_curve_covariance_size((*X.shape[:-1], len(grid)), X.dtype, max_covariance_bytes)
    joint = model.posterior(_rows(X, grid).flatten(-3, -2))
    mean = joint.mean.reshape(*joint.mean.shape[:-2], X.size(-2), grid.numel())
    distribution = MultitaskMultivariateNormal(
        mean, joint.distribution.lazy_covariance_matrix, interleaved=True
    )
    return GPyTorchPosterior(distribution)


def iter_curve_marginals(
    model: Model,
    X: Tensor,
    *,
    chunk_size: int,
    grid: Tensor | None = None,
    node_chunk_size: int | None = None,
    basis: FunctionalBasis | None = None,
    max_covariance_bytes: int | None = None,
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield inference-only mean and variance blocks in design order.

    Supply grid for coordinate models, basis for a coefficient GP, or
    neither for a model already returning curves. Never concatenate samples
    from independent calls to reconstruct a joint trajectory.
    """
    if X.ndim < 2 or not X.numel() or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Expected nonempty designs [...,q,d] and positive chunk_size.")
    if grid is None:
        if node_chunk_size is not None or max_covariance_bytes is not None:
            raise ValueError("Node chunks and coordinate covariance limits require grid.")
    else:
        if basis is not None or grid.ndim != 1 or not grid.numel():
            raise ValueError("Provide a nonempty coordinate grid without a coefficient basis.")
        if node_chunk_size is None:
            node_chunk_size = len(grid)
        if type(node_chunk_size) is not int or node_chunk_size < 1:
            raise ValueError("Expected positive node_chunk_size.")
    for block in X.split(chunk_size, dim=-2):
        with torch.no_grad():
            if grid is None:
                posterior = model.posterior(block)
                if basis is not None:
                    posterior = basis.restore_posterior(posterior)
                mean, variance = posterior.mean, posterior.variance
            else:
                means, variances = [], []
                for nodes in grid.split(node_chunk_size):
                    posterior = coordinate_posterior(
                        model, block, nodes, max_covariance_bytes=max_covariance_bytes
                    )
                    means.append(posterior.mean)
                    variances.append(posterior.variance)
                mean, variance = torch.cat(means, -1), torch.cat(variances, -1)
            del posterior
        yield mean, variance
