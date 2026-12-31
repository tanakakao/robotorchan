"""Joint Gaussian trajectory likelihoods for inverse problems."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from robotorchan.inverse.problem import InverseProblem, _check_tensor
from robotorchan.physics.state_space import PhysicalLinearDynamics
from robotorchan.temporal.axis import validate_times
from robotorchan.temporal.kalman import KalmanResult
from robotorchan.temporal.multivariate_state import multivariate_kalman_filter
from robotorchan.temporal.state_space import LinearStateSpace

_System = LinearStateSpace | PhysicalLinearDynamics
_Moments = tuple[Tensor, Tensor]


@dataclass(frozen=True, eq=False, kw_only=True)
class StateSpaceNoise:
    """Model observed minus predicted as H state plus measurement error.

    Use a [time] or [time, channel] event with strictly increasing times.
    System and initial moments may depend on one physical parameter vector.
    The initial Gaussian is defined at times[0], including when that row
    is missing. PhysicalLinearDynamics requires explicit initial moments.

    noise_variance is scalar, per channel or event-shaped. noise_covariance
    optionally adds a within-time covariance [m, m] or [time, m, m].
    Measurement errors are independent across rows conditional on the state.
    """

    times: Tensor
    system: _System | Callable[[Tensor], _System]
    noise_variance: Tensor
    initial_moments: _Moments | Callable[[Tensor], _Moments] | None = None
    noise_covariance: Tensor | None = None

    def __post_init__(self) -> None:
        validate_times(self.times)
        if not (self.times.diff() > 0).all():
            raise ValueError("Trajectory times must be strictly increasing.")
        _check_tensor("noise_variance", self.noise_variance, self.times)
        if not torch.isfinite(self.noise_variance).all() or (self.noise_variance <= 0).any():
            raise ValueError("Measurement variances must be finite and positive.")

    def _check_event(self, y: Tensor) -> None:
        _check_tensor("times", self.times, y)
        if y.ndim not in (1, 2) or len(y) != len(self.times):
            raise ValueError("Expected observations [time] or [time, channel].")
        channels = 1 if y.ndim == 1 else y.size(1)
        if self.noise_variance.shape not in ((), (channels,), y.shape):
            raise ValueError("Expected scalar, per-channel or event-shaped noise_variance.")

    def _filters(self, problem: InverseProblem, theta: Tensor) -> Iterator[KalmanResult]:
        self._check_event(problem.observed)
        result = problem.evaluate(theta)
        # Preserve all transition intervals, including fully unobserved rows.
        residual = result.residual.reshape(-1, len(result.indices))
        rows = theta.new_full((len(residual), problem.observed.numel()), torch.nan)
        rows = rows.index_copy(1, result.indices, residual).reshape(
            len(residual), len(self.times), -1
        )
        noise = self.noise_variance
        if problem.observed.ndim == 1 and noise.shape == self.times.shape:
            noise = noise[:, None]
        for point, y in zip(theta.reshape(len(rows), -1), rows, strict=True):
            model = self.system(point) if callable(self.system) else self.system
            if not isinstance(model, (LinearStateSpace, PhysicalLinearDynamics)):
                raise TypeError("Expected LinearStateSpace or PhysicalLinearDynamics.")
            initial = self.initial_moments
            yield multivariate_kalman_filter(
                model,
                self.times,
                y,
                noise,
                initial_moments=initial(point) if callable(initial) else initial,
                noise_covariance=self.noise_covariance,
            )

    def filter(self, problem: InverseProblem, theta: Tensor) -> KalmanResult:
        """Return the complete filtering history conditional on one physical vector."""
        if theta.ndim != 1:
            raise ValueError("Filtering history requires one parameter vector.")
        return next(self._filters(problem, theta))

    def log_likelihood(self, problem: InverseProblem, theta: Tensor) -> Tensor:
        """Sum conditional innovation log densities separately for each candidate."""
        scores = torch.stack([r.log_likelihood for r in self._filters(problem, theta)])
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite trajectory log likelihood.")
        return scores.reshape(theta.shape[:-1])
