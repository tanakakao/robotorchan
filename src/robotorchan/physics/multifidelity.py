"""Physical bias and hierarchical residual components for fidelity-aware GPs."""

from collections.abc import Sequence

import torch
from gpytorch.kernels import Kernel
from gpytorch.module import Module
from torch import Tensor

from robotorchan.physics.coordinates import AffinePhysicsCoordinates
from robotorchan.physics.discrepancy import ModulatedResidualKernel, PhysicalFunction, _evaluate
from robotorchan.physics.parameters import PhysicalParameter


class FidelityBias(Module):
    """Add a deterministic bias that vanishes at a specified target fidelity.

    The physical model and bias receive the full physical input. The fidelity
    coordinate is not implicitly normalized. The power is fixed and positive.
    """

    def __init__(
        self,
        physical_model: PhysicalFunction,
        bias: PhysicalFunction,
        *,
        fidelity_dim: int,
        target: float = 1.0,
        power: int = 1,
    ) -> None:
        super().__init__()
        if type(power) is not int or power < 1:
            raise ValueError("Power must be a positive integer.")
        self.physical_model = physical_model
        self.bias = bias
        self.fidelity_dim = fidelity_dim
        self.target = PhysicalParameter(target)
        self.power = power

    def forward(self, x: Tensor) -> Tensor:
        gap = self.target().to(x) - x[..., self.fidelity_dim]
        return _evaluate(self.physical_model, x) + gap.pow(self.power) * _evaluate(self.bias, x)


class AutoregressiveFidelityLoading(Module):
    """Loading of one independent innovation in an ordered discrete fidelity GP.

    Levels are encoded by integers 0,...,L-1. For innovation j, its loading at
    level i is zero for i<j and the product of transition scales j+1,...,i
    otherwise. Scales may be trainable PhysicalParameters or deterministic
    functions of design inputs. A callable must give the same scale across
    fidelity codes at a fixed design; this is a caller contract.
    """

    def __init__(
        self,
        innovation: int,
        transitions: Sequence[float | PhysicalParameter | PhysicalFunction],
        *,
        fidelity_dim: int,
    ) -> None:
        super().__init__()
        if type(innovation) is not int or not 0 <= innovation <= len(transitions):
            raise ValueError("Innovation index must be within the fidelity levels.")
        self.innovation = innovation
        self.fidelity_dim = fidelity_dim
        self.transitions = tuple(
            PhysicalParameter(v) if isinstance(v, (int, float)) else v for v in transitions
        )
        for i, transition in enumerate(self.transitions):
            if isinstance(transition, torch.nn.Module):
                self.add_module(f"transition_{i}", transition)

    def forward(self, x: Tensor) -> Tensor:
        level = x[..., self.fidelity_dim]
        count = len(self.transitions)
        if not ((level == level.round()) & (level >= 0) & (level <= count)).all():
            raise ValueError("Expected integer fidelity levels within the hierarchy.")
        loading = torch.ones_like(level)
        for i in range(self.innovation, count):
            transition = self.transitions[i]
            scale = (
                transition().to(x)
                if isinstance(transition, PhysicalParameter)
                else _evaluate(transition, x)
            )
            loading = loading * torch.where(level > i, scale, torch.ones_like(level))
        return torch.where(level >= self.innovation, loading, torch.zeros_like(level))


def autoregressive_fidelity_kernel(
    kernels: Sequence[Kernel],
    transitions: Sequence[float | PhysicalParameter | PhysicalFunction],
    *,
    fidelity_dim: int,
    coordinates: AffinePhysicsCoordinates | None = None,
) -> Kernel:
    """Compose independent innovation kernels into a joint fidelity covariance.

    Supply one kernel per level, operating only on design features through
    active_dims. Their outputs are dimensionless innovation covariances; the
    shared loading scale follows ModulatedResidualKernel's unit convention.
    Use the result as the full covariance of an ordinary SingleTaskGP, not
    inside a second native fidelity kernel. Fidelity codes are discrete.
    Input-dependent transition functions preserve Gaussianity conditional on
    their parameters; nonlinear transformations of random outputs do not.
    """
    if not kernels or len(kernels) != len(transitions) + 1:
        raise ValueError("Require one innovation kernel per fidelity level.")
    if len({id(kernel) for kernel in kernels}) != len(kernels):
        raise ValueError("Innovation kernels must be distinct modules.")
    scales = [
        PhysicalParameter(value) if isinstance(value, (int, float)) else value
        for value in transitions
    ]
    terms = [
        ModulatedResidualKernel(
            kernel,
            AutoregressiveFidelityLoading(i, scales, fidelity_dim=fidelity_dim),
            coordinates=coordinates,
        )
        for i, kernel in enumerate(kernels)
    ]
    return terms[0] if len(terms) == 1 else sum(terms[1:], terms[0])
