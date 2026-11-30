"""Models with genuinely temporal inference semantics."""

from robotorchan.models.temporal.adaptive import AdaptiveUpdateResult, adaptive_streaming_update
from robotorchan.models.temporal.adaptive_multioutput import (
    MultioutputAdaptiveUpdateResult,
    adaptive_multioutput_streaming_update,
)
from robotorchan.models.temporal.censored import CensoredSingleTaskGP, censored_gaussian_log_prob
from robotorchan.models.temporal.colored_noise import ColoredNoiseStateSpaceGP
from robotorchan.models.temporal.gpssm import GPStateSpaceModel
from robotorchan.models.temporal.lmc import LongFormatMultiOutputGP
from robotorchan.models.temporal.multioutput_colored_noise import (
    MultiOutputColoredNoiseStateSpaceGP,
)
from robotorchan.models.temporal.multivariate_state import MultiOutputStateSpaceMaternGP
from robotorchan.models.temporal.online import condition_temporal_gp, continue_temporal_svgp
from robotorchan.models.temporal.online_multioutput import (
    make_multioutput_streaming_gp,
    update_multioutput_streaming_gp,
)
from robotorchan.models.temporal.scalable import (
    make_temporal_local_gp,
    make_temporal_multioutput_svgp,
    make_temporal_ski_gp,
    make_temporal_svgp,
    temporal_inducing_indices,
    temporal_local_indices,
)
from robotorchan.models.temporal.scenario import ScenarioMomentGP
from robotorchan.models.temporal.state_space import StateSpaceMaternGP
from robotorchan.models.temporal.streaming import StreamingVariationalGP
from robotorchan.models.temporal.weighted import make_temporal_weighted_gp
from robotorchan.models.temporal.weighted_variational import (
    WeightedVariationalELBO,
    fit_temporal_weighted_svgp,
)

__all__ = [
    "AdaptiveUpdateResult",
    "CensoredSingleTaskGP",
    "ColoredNoiseStateSpaceGP",
    "GPStateSpaceModel",
    "LongFormatMultiOutputGP",
    "MultiOutputColoredNoiseStateSpaceGP",
    "MultiOutputStateSpaceMaternGP",
    "MultioutputAdaptiveUpdateResult",
    "ScenarioMomentGP",
    "StateSpaceMaternGP",
    "StreamingVariationalGP",
    "WeightedVariationalELBO",
    "adaptive_multioutput_streaming_update",
    "adaptive_streaming_update",
    "censored_gaussian_log_prob",
    "condition_temporal_gp",
    "continue_temporal_svgp",
    "fit_temporal_weighted_svgp",
    "make_multioutput_streaming_gp",
    "make_temporal_local_gp",
    "make_temporal_multioutput_svgp",
    "make_temporal_ski_gp",
    "make_temporal_svgp",
    "make_temporal_weighted_gp",
    "temporal_inducing_indices",
    "temporal_local_indices",
    "update_multioutput_streaming_gp",
]
