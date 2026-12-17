"""Candidate pools shared by safe selection and safe-set expansion."""

import torch
from torch import Tensor

from robotorchan.optim.backends.sampling import (
    sample_candidate_batches,
    sample_mixed_candidate_batches,
)
from robotorchan.optim.domains.variable_space import MixedVariableSpace


def _sample_safe_candidate_batches(
    bounds: Tensor,
    num_samples: int,
    q: int,
    seed: int | None,
    variable_space: MixedVariableSpace | None,
) -> Tensor:
    """Sample [n, q, d] while retaining the established Safe BO draw semantics."""
    if variable_space is not None:
        return sample_mixed_candidate_batches(variable_space, num_samples, q=q, seed=seed)
    if q > 1:
        return sample_candidate_batches(bounds, num_samples, q, seed=seed)
    # Preserve the original single-point Sobol draw dtype and subsequent cast.
    # The generic backend draws directly in bounds.dtype and can differ.
    engine = torch.quasirandom.SobolEngine(bounds.shape[1], scramble=True, seed=seed)
    unit = engine.draw(num_samples).to(dtype=bounds.dtype, device=bounds.device)
    return (bounds[0] + (bounds[1] - bounds[0]) * unit).unsqueeze(1)
