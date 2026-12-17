"""Shared public-space projection for embedded acquisition searches."""

from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction, OneShotAcquisitionFunction
from torch import Tensor


def _project_to_original_box(Z: Tensor, embedding: Tensor, bounds: Tensor) -> tuple[Tensor, Tensor]:
    """Project embedded coordinates through a normalized ``[-1, 1]^d`` box."""
    if Z.shape[-1] != embedding.shape[-1]:
        raise ValueError("Z last dimension must equal embedding_dim.")
    raw_normalized = Z @ embedding.transpose(-2, -1)
    normalized = raw_normalized.clamp(-1.0, 1.0)
    center = bounds.mean(dim=0)
    half_range = 0.5 * (bounds[1] - bounds[0])
    X = center + half_range * normalized
    clipping_distance = (raw_normalized - normalized).norm(dim=-1)
    return X, clipping_distance


class _ProjectedAcquisition(AcquisitionFunction):
    """Map search coordinates and greedy pending candidates into public units."""

    def __init__(
        self, acq_function: AcquisitionFunction, project: Callable[[Tensor], Tensor]
    ) -> None:
        if isinstance(acq_function, OneShotAcquisitionFunction):
            raise NotImplementedError(
                "One-shot acquisitions require a dedicated embedding strategy."
            )
        super().__init__(model=acq_function.model)
        self.acq_function = acq_function
        self.project = project
        self._log = acq_function._log
        self._original_pending = getattr(acq_function, "X_pending", None)
        self.X_pending = None
        self._pending_changed = False

    def forward(self, Z: Tensor) -> Tensor:
        return self.acq_function(self.project(Z))

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is None:
            self.restore_pending()
            return
        projected = self.project(X_pending.detach())
        if self._original_pending is not None:
            projected = torch.cat((self._original_pending, projected), dim=-2)
        self._pending_changed = True
        self.acq_function.set_X_pending(projected)
        super().set_X_pending(X_pending)

    def restore_pending(self) -> None:
        """Restore the caller's pending points, including on optimizer failure."""
        if self._pending_changed:
            self.acq_function.set_X_pending(self._original_pending)
            self._pending_changed = False
        self.X_pending = None
