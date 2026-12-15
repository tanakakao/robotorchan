"""Machine-readable capability metadata for robotorchan acquisitions."""

from dataclasses import dataclass
from enum import StrEnum

from robotorchan.models.capabilities import ObservationType


class AcquisitionPurpose(StrEnum):
    BAYESIAN_OPTIMIZATION = "bayesian_optimization"
    ACTIVE_LEARNING = "active_learning"


class AcquisitionTarget(StrEnum):
    LATENT = "latent"
    CLASS_PROBABILITY = "class_probability"
    LABEL_UNCERTAINTY = "label_uncertainty"


class PosteriorRequirement(StrEnum):
    EXTERNAL_PARAMETER_POSTERIOR = "external_parameter_posterior"
    MARGINAL_MOMENTS = "marginal_moments"
    JOINT_GAUSSIAN = "joint_gaussian"
    POSTERIOR_SAMPLES = "posterior_samples"


@dataclass(frozen=True, slots=True)
class AcquisitionCapabilities:
    purpose: AcquisitionPurpose
    posterior_requirement: PosteriorRequirement
    observation_types: frozenset[ObservationType] = frozenset({ObservationType.REGRESSION})
    target: AcquisitionTarget = AcquisitionTarget.LATENT
    max_q: int | None = None
    supports_multi_output: bool = False
    supports_structured_output: bool = False
    supports_ensemble: bool = False
    requires_single_output: bool = False
    # Output / black-box constrained-BO composition support only. This flag must
    # never be used to infer candidate/input-space feasibility support; that is an
    # optimizer concern represented independently by optim.CandidateConstraints.
    supports_constraints: bool = False
    supports_multi_objective: bool = False
    monte_carlo: bool = False
    requires_fantasize: bool = False
    requires_multi_fidelity: bool = False
    one_shot: bool = False
    requires_preference: bool = False
    requires_heterogeneous_model: bool = False
    requires_derivative_free: bool = False
    supports_decoupled: bool = False
    supports_masked_pending: bool = False


@dataclass(frozen=True, slots=True)
class AcquisitionRegistryEntry:
    acquisition_name: str
    capabilities: AcquisitionCapabilities
    implementation_strategy: str
    limitations: tuple[str, ...] = ()
