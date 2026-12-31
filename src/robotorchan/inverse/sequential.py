"""Sequential conditioning of static parameters on physical measurements."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import MultivariateNormal

from robotorchan.inverse.posterior import _check_covariance
from robotorchan.inverse.problem import _check_tensor
from robotorchan.physics.data_assimilation.extended_kalman import _gaussian_measurement_update


def _check_ids(ids: frozenset[str] | Sequence[str]) -> None:
    if any(not isinstance(key, str) or not key.strip() for key in ids):
        raise ValueError("Observation IDs must be nonempty strings.")


@dataclass(frozen=True, eq=False)
class GaussianInverseState:
    """An unbatched Gaussian belief and the IDs of all measurements it includes.

    Start with the prior and no IDs. When resuming, supply every previously
    conditioned ID. Keep the returned state and treat its tensors as immutable.
    IDs identify observations, not design locations or pending experiments.
    """

    posterior: MultivariateNormal
    observation_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.posterior, MultivariateNormal) or self.posterior.batch_shape:
            raise ValueError("Expected an unbatched MultivariateNormal.")
        mean = self.posterior.mean
        if (
            mean.dtype not in (torch.float32, torch.float64)
            or not mean.numel()
            or not torch.isfinite(mean).all()
        ):
            raise ValueError("Expected a finite nonempty float32 or float64 parameter mean.")
        _check_covariance(self.posterior.covariance_matrix, mean)
        if not isinstance(self.observation_ids, frozenset):
            raise TypeError("Previously observed IDs must be a frozenset.")
        _check_ids(self.observation_ids)

    def update(
        self,
        sensitivity: Tensor,
        observed: Tensor,
        noise_covariance: Tensor,
        *,
        observation_ids: Sequence[str],
    ) -> "GaussianInverseState":
        """Condition once on y = H theta + noise and return a new state.

        H is [q, p], y is [q] and centered Gaussian noise has positive
        definite covariance [q, q]. Subtract known offsets from y first.
        Errors may correlate within this batch but must be independent
        across updates and independent of theta. Supply one stable ID per
        row. Repeated designs require fresh measurements and distinct IDs.
        """
        mean = self.posterior.mean
        _check_tensor("observed", observed, mean)
        _check_tensor("sensitivity", sensitivity, mean)
        if observed.ndim != 1 or not observed.numel() or not torch.isfinite(observed).all():
            raise ValueError("Expected finite observations [q].")
        if sensitivity.shape != (len(observed), len(mean)) or not torch.isfinite(sensitivity).all():
            raise ValueError("Expected finite sensitivity [q, p].")
        if (
            isinstance(observation_ids, str)
            or not isinstance(observation_ids, Sequence)
            or len(observation_ids) != len(observed)
        ):
            raise ValueError("Supply one observation ID per measurement.")
        _check_ids(observation_ids)
        ids = frozenset(observation_ids)
        if len(ids) != len(observed) or not ids.isdisjoint(self.observation_ids):
            raise ValueError("Duplicate or previously assimilated observation ID.")
        _check_covariance(noise_covariance, observed)
        updated, covariance, _ = _gaussian_measurement_update(
            mean,
            self.posterior.covariance_matrix,
            sensitivity,
            noise_covariance,
            observed - sensitivity @ mean,
            torch.eye(len(mean), dtype=mean.dtype, device=mean.device),
        )
        return GaussianInverseState(
            MultivariateNormal(updated, covariance_matrix=covariance),
            self.observation_ids | ids,
        )
