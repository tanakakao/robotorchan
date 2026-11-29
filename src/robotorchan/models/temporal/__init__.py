"""Models with genuinely temporal inference semantics."""

from robotorchan.models.temporal.gpssm import GPStateSpaceModel
from robotorchan.models.temporal.state_space import StateSpaceMaternGP

__all__ = ["GPStateSpaceModel", "StateSpaceMaternGP"]
