"""Declarative problem specification for capability-aware workflows."""

from dataclasses import dataclass
from enum import StrEnum

from robotorchan.models.capabilities import InputType, TaskType
from robotorchan.optim.domains.variable_space import MixedVariableSpace


class ProblemPurpose(StrEnum):
    BAYESIAN_OPTIMIZATION = "bayesian_optimization"
    ACTIVE_LEARNING = "active_learning"


class ObservationKind(StrEnum):
    REGRESSION = "regression"
    BINARY = "binary"
    MULTICLASS = "multiclass"
    ORDINAL = "ordinal"


class ObjectiveType(StrEnum):
    SINGLE = "single"
    MULTI = "multi"


class OutputType(StrEnum):
    SINGLE = "single"
    MULTI = "multi"


@dataclass(frozen=True, slots=True)
class ProblemSpec:
    """Describe problem requirements without selecting an implementation."""

    purpose: ProblemPurpose
    input_type: InputType = InputType.CONTINUOUS
    task_type: TaskType = TaskType.SINGLE
    output_type: OutputType = OutputType.SINGLE
    objective_type: ObjectiveType | None = None
    multi_fidelity: bool = False
    structured_output: bool = False
    high_dimensional: bool = False
    robust: bool = False
    preference: bool = False
    q: int = 1
    constrained: bool = False
    observation_kind: ObservationKind = ObservationKind.REGRESSION
    candidate_constrained: bool = False
    decoupled: bool = False
    masked_pending: bool = False
    temporal: bool = False
    deadline_aware: bool = False
    forecast_context: bool = False
    fidelity_granularity: str | None = None

    @classmethod
    def from_variable_space(
        cls,
        *,
        purpose: ProblemPurpose,
        variable_space: MixedVariableSpace | None = None,
        **kwargs,
    ) -> "ProblemSpec":
        """Infer the existing domain capability flag from normalized coordinates."""
        has_discrete = variable_space is not None and bool(
            variable_space.integer_dims or variable_space.categorical_dims
        )
        input_type = InputType.MIXED if has_discrete else InputType.CONTINUOUS
        if "input_type" in kwargs and InputType(kwargs.pop("input_type")) is not input_type:
            raise ValueError("input_type conflicts with variable_space.")
        return cls(purpose=purpose, input_type=input_type, **kwargs)

    def __post_init__(self) -> None:
        """Validate purpose-specific fields."""
        for name, enum in (
            ("purpose", ProblemPurpose),
            ("input_type", InputType),
            ("task_type", TaskType),
            ("output_type", OutputType),
            ("objective_type", ObjectiveType),
            ("observation_kind", ObservationKind),
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, enum(value))
        if self.decoupled and self.output_type is not OutputType.MULTI:
            raise ValueError("decoupled evaluation requires multi-output observations")
        if self.deadline_aware and not (self.temporal and self.decoupled):
            raise ValueError("deadline_aware requires temporal decoupled evaluation")
        if self.forecast_context and not self.temporal:
            raise ValueError("forecast_context requires a temporal problem")
        if self.fidelity_granularity is not None:
            if self.fidelity_granularity not in ("batch", "candidate", "output"):
                raise ValueError("invalid fidelity_granularity")
            if not (self.temporal and self.multi_fidelity and self.decoupled):
                raise ValueError("fidelity_granularity requires temporal decoupled multi-fidelity")
        if self.masked_pending and not self.decoupled:
            raise ValueError("masked_pending requires decoupled evaluation")
        if self.q < 1:
            raise ValueError("q must be at least 1")
        if self.purpose is ProblemPurpose.BAYESIAN_OPTIMIZATION:
            if self.objective_type is None:
                object.__setattr__(self, "objective_type", ObjectiveType.SINGLE)
            if (
                self.objective_type is ObjectiveType.MULTI
                and self.output_type is not OutputType.MULTI
            ):
                raise ValueError("multi-objective optimization requires multi-output observations")
            return
        if self.objective_type is not None:
            raise ValueError("objective_type is only defined for Bayesian optimization")
        if self.constrained:
            raise ValueError("constrained is only defined for Bayesian optimization")
