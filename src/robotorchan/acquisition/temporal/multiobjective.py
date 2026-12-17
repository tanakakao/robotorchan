"""Target-time plug-in constrained hypervolume improvement."""

from collections.abc import Sequence

import torch
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.models import ModelListGP
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    FastNondominatedPartitioning,
)
from torch import Tensor

from robotorchan.models.temporal.multiobjective import temporal_reference_outcomes


def make_temporal_logehvi(
    model: ModelListGP,
    reference_X: Tensor,
    ref_point: Tensor,
    *,
    target_time: float,
    time_dim: int = 0,
    objective_indices: Sequence[int],
    constraint_indices: Sequence[int] = (),
    mc_samples: int = 128,
    seed: int | None = None,
) -> qLogExpectedHypervolumeImprovement:
    """Use a predicted same-time Pareto reference and native sampled constraints.

    All objectives are maximized; constraints are feasible at residual <= 0.
    The reference design is caller-supplied and must satisfy input constraints.
    This plug-in method is not noisy EHVI or a guarantee of safe evaluations.
    Optimize candidates at target_time using optimize_acqf_at_time.
    """
    if reference_X.ndim != 2 or not len(reference_X):
        raise ValueError("Expected a nonempty reference design")
    if not -reference_X.shape[-1] <= time_dim < reference_X.shape[-1]:
        raise ValueError("Invalid time dimension")
    target = reference_X.new_tensor(target_time)
    if not torch.isfinite(target) or not torch.all(reference_X[:, time_dim] == target):
        raise ValueError("Reference inputs must all be at target time")
    objectives, constraints = list(objective_indices), list(constraint_indices)
    indices = objectives + constraints
    if (
        len(objectives) < 2
        or len(set(indices)) != len(indices)
        or any(type(i) is not int or not 0 <= i < model.num_outputs for i in indices)
        or ref_point.shape != (len(objectives),)
        or ref_point.dtype != reference_X.dtype
        or ref_point.device != reference_X.device
        or not torch.isfinite(ref_point).all()
        or type(mc_samples) is not int
        or mc_samples < 1
    ):
        raise ValueError("Invalid objective, constraint, reference point or sample specification")
    means = temporal_reference_outcomes(model, reference_X)
    feasible = (means[:, constraints] <= 0).all(dim=-1)
    partitioning = FastNondominatedPartitioning(
        ref_point=ref_point, Y=means[feasible][:, objectives]
    )
    return qLogExpectedHypervolumeImprovement(
        model=model,
        ref_point=ref_point.tolist(),
        partitioning=partitioning,
        objective=IdentityMCMultiOutputObjective(outcomes=objectives),
        constraints=[lambda samples, i=i: samples[..., i] for i in constraints] or None,
        sampler=SobolQMCNormalSampler(torch.Size([mc_samples]), seed=seed),
    )
