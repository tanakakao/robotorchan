"""Local integrated variance and exact Gaussian curve observation design."""

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.models.model import Model
from botorch.utils.sampling import draw_sobol_normal_samples
from botorch.utils.transforms import t_batch_mode_transform
from torch import Tensor

from robotorchan.functional.outputs import coordinate_posterior
from robotorchan.functional.uncertainty import curve_covariance
from robotorchan.physics.integral import trapezoid_weights


def _measure(value: float | Tensor, like: Tensor, name: str) -> Tensor:
    data = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if not torch.isfinite(data).all() or (data < 0).any() or not data.any():
        raise ValueError(f"Expected finite nonnegative {name} with positive total.")
    return data.detach().clone()


def _mask(mask: Tensor | None, rows: int, weights: Tensor) -> Tensor:
    shape = (rows, weights.numel())
    if mask is None:
        return torch.ones(shape, dtype=torch.bool, device=weights.device)
    if mask.shape != shape or mask.dtype != torch.bool or mask.device != weights.device:
        raise ValueError("Expected boolean mask [rows, nodes * channels] on the design device.")
    return mask


def _whiten(cov: Tensor, cross: Tensor, noise: Tensor) -> Tensor:
    # Each column's squared norm is the variance reduction at one target.
    matrix = (cov + cov.mT) * 0.5 + torch.diag_embed(noise)
    return torch.linalg.solve_triangular(torch.linalg.cholesky(matrix), cross, upper=False)


class qFunctionalVariance(AcquisitionFunction):
    """Score latent curve uncertainty or its reduction per unit cost.

    Without reference_points, score local integrated variance per cost.
    With reference_points [r,d], compute joint IVR over that fixed population.
    grid=None denotes scalar output. Otherwise outputs are node-major [m*c].
    Supply coordinates=True for a scalar GP on augmented [design, node] rows.
    Measurement noise is a positive variance in original response units.
    """

    def __init__(
        self,
        model: Model,
        grid: Tensor | None = None,
        *,
        reference_points: Tensor | None = None,
        reference_weights: Tensor | None = None,
        channel_weights: Tensor | None = None,
        coordinates: bool = False,
        noise_variance: float | Tensor,
        cost: float | Tensor = 1.0,
        X_evaluation_mask: Tensor | None = None,
        X_pending: Tensor | None = None,
        pending_mask: Tensor | None = None,
    ) -> None:
        super().__init__(model=model)
        if grid is None:
            if coordinates or channel_weights is not None or reference_points is None:
                raise ValueError("Scalar queries require reference_points and no curve options.")
            weights = reference_points.new_ones(1)
        else:
            weights = trapezoid_weights(grid)
            expected = getattr(getattr(model, "output_reducer", None), "grid", None)
            if expected is not None and not torch.equal(expected, grid):
                raise ValueError("Grid must match the output basis.")
            if channel_weights is not None:
                channels = _measure(channel_weights, grid, "channel weights")
                if channels.ndim != 1 or coordinates:
                    raise ValueError("Use channel weights [c] with packed curve outputs.")
                weights = (weights[:, None] * channels).flatten()
        if reference_points is None:
            if reference_weights is not None or X_evaluation_mask is not None:
                raise ValueError("Partial queries and reference weights require global IVR.")
            target = None
        else:
            ref = reference_points
            if ref.ndim != 2 or not ref.numel() or not torch.isfinite(ref).all():
                raise ValueError("Expected finite reference_points [r,d].")
            if not ref.is_floating_point():
                raise ValueError("Use floating point designs.")
            if ref.dtype != weights.dtype or ref.device != weights.device:
                raise ValueError("Reference and grid must share dtype and device.")
            mass = ref.new_ones(len(ref))
            if reference_weights is not None:
                mass = _measure(reference_weights, ref, "reference weights")
                if mass.shape != (len(ref),):
                    raise ValueError("Expected one weight per reference design.")
            target = (mass[:, None] / mass.sum() * weights).flatten()
        self.coordinates = coordinates
        self.register_buffer("grid", grid)
        self.register_buffer("weights", weights)
        self.register_buffer("reference_points", reference_points)
        self.register_buffer("target", target)
        self.register_buffer("X_evaluation_mask", X_evaluation_mask)
        for name, value in (("noise_variance", noise_variance), ("cost", cost)):
            data = _measure(value, weights, name)
            if data.ndim > 1 or data.shape not in ((), weights.shape) or (data <= 0).any():
                raise ValueError(f"Expected positive {name} per output or a scalar.")
            self.register_buffer(name, data)
        self.register_buffer("X_pending", None)
        self.register_buffer("pending_mask", None)
        self.set_X_pending(X_pending, pending_mask)

    def set_X_pending(
        self, X_pending: Tensor | None = None, pending_mask: Tensor | None = None
    ) -> None:
        """Replace pending designs and their measurement mask together."""
        if X_pending is None:
            if pending_mask is not None:
                raise ValueError("A pending mask needs pending designs.")
            self.X_pending = None
            self.pending_mask = None
            return
        if X_pending.ndim != 2 or not X_pending.numel() or not torch.isfinite(X_pending).all():
            raise ValueError("Expected finite pending designs [p,d].")
        mask = _mask(pending_mask, len(X_pending), self.weights)
        if not mask.any(-1).all():
            raise ValueError("Each pending design must include a measurement.")
        self.X_pending = X_pending.detach().clone()
        self.pending_mask = mask.clone()

    def _conditional(self, X: Tensor) -> Tensor:
        if X.dtype != self.weights.dtype or X.device != self.weights.device:
            raise ValueError("Designs must match the integration weights.")
        parts = [X]
        for block in (self.reference_points, self.X_pending):
            if block is not None:
                parts.append(block.expand(*X.shape[:-2], *block.shape))
        points = torch.cat(parts, dim=-2)
        if self.coordinates:
            posterior = coordinate_posterior(self.model, points, self.grid)
        else:
            posterior = self.model.posterior(points)
        width = self.weights.numel()
        if posterior.mean.shape != (*points.shape[:-1], width):
            raise ValueError("Expected one Gaussian output vector per design on the given grid.")
        cov = curve_covariance(posterior)
        if self.pending_mask is None:
            return cov
        n = cov.size(-1) - self.pending_mask.numel()
        keep = self.pending_mask.flatten()
        noise = self.noise_variance.expand_as(self.pending_mask)[self.pending_mask]
        obs = cov[..., n:, n:][..., keep, :][..., keep]
        root = _whiten(obs, cov[..., n:, :n][..., keep, :], noise)
        return cov[..., :n, :n] - root.mT @ root

    @t_batch_mode_transform()
    def forward(self, X: Tensor) -> Tensor:
        """Evaluate a joint batch of experiments, charging only new observations."""
        mask = _mask(self.X_evaluation_mask, X.size(-2), self.weights)
        if not mask.any(-1).all():
            raise ValueError("Select at least one measurement per candidate.")
        cov = self._conditional(X)
        if self.cost.ndim == 0:
            price = self.cost * len(mask)
        else:
            price = self.cost.expand_as(mask)[mask].sum()
        if self.target is None:
            return (cov.diagonal(dim1=-2, dim2=-1) @ self.weights.repeat(len(mask))) / price
        n = mask.numel()
        keep = mask.flatten()
        noise = self.noise_variance.expand_as(mask)[mask]
        obs = cov[..., :n, :n][..., keep, :][..., keep]
        root = _whiten(obs, cov[..., :n, n:][..., keep, :], noise)
        return (root.square().sum(-2) @ self.target) / price

    def measurement_scores(self, X: Tensor, *, observed: Tensor | None = None) -> Tensor:
        """Score each possible single reading in a finite pool, excluding known readings.

        Return [pool, nodes * channels]. Ineligible readings have score -inf.
        Training observations must already be conditioned into the model.
        """
        if self.target is None or self.X_evaluation_mask is not None or X.ndim != 2:
            raise ValueError("Use global IVR with an unmasked pool [pool,d].")
        cov = self._conditional(X)
        n = len(X) * self.weights.numel()
        gain = (cov[:n, n:].square() @ self.target).reshape(len(X), -1)
        variance = cov.diagonal()[:n].reshape_as(gain)
        scores = gain / (variance + self.noise_variance) / self.cost
        if observed is not None:
            scores = scores.masked_fill(_mask(observed, len(X), self.weights), -torch.inf)
        if self.X_pending is not None:
            match = (X[:, None, :] == self.X_pending).all(-1)
            busy = (match[..., None] & self.pending_mask).any(1)
            scores = scores.masked_fill(busy, -torch.inf)
        if not torch.isfinite(scores).any():
            raise ValueError("No available measurements.")
        return scores


class CurveKnowledgeGradient(AcquisitionFunction):
    """One-step curve target value of information per experiment cost.

    Decisions are a fixed finite set (typically at target fidelity).
    X contains one proposed design including its actual fidelity per batch.
    mask [1,m] selects the grid readings returned by this experiment.
    The utility is negative integrated squared error on the decision grid.
    """

    def __init__(
        self,
        model: Model,
        decisions: Tensor,
        grid: Tensor,
        target: Tensor,
        *,
        noise_variance: float | Tensor,
        cost: float = 1.0,
        mask: Tensor | None = None,
        fantasies: int = 128,
        seed: int = 0,
    ) -> None:
        super().__init__(model=model)
        if decisions.ndim != 2 or not decisions.numel() or not torch.isfinite(decisions).all():
            raise ValueError("Expected finite decisions [r,d].")
        if grid.ndim != 1 or target.shape != grid.shape or not torch.isfinite(target).all():
            raise ValueError("Expected a finite target on the reference grid.")
        if any(v.dtype != grid.dtype or v.device != grid.device for v in (target, decisions)):
            raise ValueError("Decisions, target and grid must share dtype and device.")
        if type(fantasies) is not int or fantasies < 2:
            raise ValueError("Use at least two fantasies.")
        selected = _mask(mask, 1, grid)[0]
        if not selected.any():
            raise ValueError("Select at least one reading.")
        noise = _measure(noise_variance, grid, "noise variance")
        if noise.shape not in ((), grid.shape) or (noise <= 0).any():
            raise ValueError("Expected positive scalar or per-node variance.")
        price = _measure(cost, grid, "cost")
        if price.ndim:
            raise ValueError("Expected a scalar experiment cost.")
        self.register_buffer("price", price)
        self.register_buffer("grid", grid)
        self.register_buffer("weights", trapezoid_weights(grid))
        self.register_buffer("target", target)
        self.register_buffer("decisions", decisions)
        self.register_buffer("selected", selected.clone())
        self.register_buffer("noise", noise.expand_as(grid)[selected])
        self.register_buffer(
            "normals",
            draw_sobol_normal_samples(
                d=int(selected.sum()), n=fantasies, seed=seed, dtype=grid.dtype, device=grid.device
            ),
        )

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        if X_pending is not None:
            raise NotImplementedError("Curve knowledge gradient requires completed experiments.")
        super().set_X_pending(None)

    @t_batch_mode_transform(expected_q=1)
    def forward(self, X: Tensor) -> Tensor:
        m = self.grid.numel()
        points = torch.cat((X, self.decisions.expand(*X.shape[:-2], *self.decisions.shape)), -2)
        posterior = coordinate_posterior(self.model, points, self.grid)
        cov = curve_covariance(posterior)
        obs = cov[..., :m, :m][..., self.selected, :][..., self.selected]
        cross = cov[..., :m, m:][..., self.selected, :]
        root = _whiten(obs, cross, self.noise)
        mean = posterior.mean[..., 1:, :]
        variance = cov[..., m:, m:].diagonal(dim1=-2, dim2=-1).reshape_as(mean)
        current = ((mean - self.target).square() + variance) @ self.weights
        # Gaussian conditional means for all decisions share each fantasy.
        shift = (self.normals @ root).unflatten(-1, mean.shape[-2:])
        remaining = variance - root.square().sum(-2).reshape_as(mean)
        loss = (
            (mean.unsqueeze(-3) + shift - self.target).square() + remaining.unsqueeze(-3)
        ) @ self.weights
        # Compare with retaining today's best decision under the same fantasy.
        best = current.argmin(-1, keepdim=True).unsqueeze(-2).expand(*loss.shape[:-1], 1)
        gain = loss.gather(-1, best).squeeze(-1) - loss.amin(-1)
        return gain.mean(-1) / self.price
