"""Acquisition-function optimization and search-strategy interfaces."""

from robotorchan.optim.backend_support import apply_fixed_features, optimize_acqf_sequential
from robotorchan.optim.base import SearchResult, SearchStrategy
from robotorchan.optim.capabilities import (
    BOTORCH_MIXED_OPTIMIZER_CAPABILITIES,
    BOTORCH_OPTIMIZER_CAPABILITIES,
    CMAES_OPTIMIZER_CAPABILITIES,
    DIFFERENTIAL_EVOLUTION_OPTIMIZER_CAPABILITIES,
    GENETIC_ALGORITHM_OPTIMIZER_CAPABILITIES,
    HYBRID_OPTIMIZER_CAPABILITIES,
    MIXED_GENETIC_ALGORITHM_OPTIMIZER_CAPABILITIES,
    MIXED_NSGA2_OPTIMIZER_CAPABILITIES,
    NSGA2_OPTIMIZER_CAPABILITIES,
    OPTIMIZER_CAPABILITIES,
    PSO_OPTIMIZER_CAPABILITIES,
    SAMPLING_OPTIMIZER_CAPABILITIES,
    TORCH_OPTIMIZER_CAPABILITIES,
    ConstraintHandling,
    ConstraintHandlingCapabilities,
    OptimizerCapabilities,
    get_optimizer_capabilities,
)
from robotorchan.optim.constraints.contracts import (
    CandidateConstraints,
    LinearConstraint,
    NonlinearConstraint,
    NonlinearConstraintCallable,
)
from robotorchan.optim.contextual import ContextualOptimizer
from robotorchan.optim.decoupled import optimize_acqf_decoupled
from robotorchan.optim.dispatch import OptimizerName, optimize_acqf
from robotorchan.optim.domains import MixedVariableSpace, hamming_distance, hamming_neighbors
from robotorchan.optim.dynamic import optimize_acqf_at_time
from robotorchan.optim.dynamic_loop import DynamicBOResult, run_dynamic_bo
from robotorchan.optim.dynamic_sampling import select_dynamic_thompson_candidates
from robotorchan.optim.embedding import (
    ALEBOStrategy,
    BAxUSState,
    BAxUSStrategy,
    BAxUSThompsonSamplingStrategy,
    HeSBOStrategy,
    REMBOStrategy,
    update_baxus_state,
)
from robotorchan.optim.factory import (
    create_model_proposal,
    create_optimizer,
    list_model_proposals,
    list_optimizers,
)
from robotorchan.optim.functional import make_curve_improvement, optimize_profile_acqf
from robotorchan.optim.latent import (
    LatentReconstruction,
    LatentSpaceStrategy,
    PCAReconstruction,
    RandomProjectionReconstruction,
)
from robotorchan.optim.one_shot import (
    gen_augmented_one_shot_initial_conditions,
    optimize_mixed_one_shot_acqf,
)
from robotorchan.optim.safety.expansion import propose_safe_expansion
from robotorchan.optim.safety.selection import optimize_safe_acqf
from robotorchan.optim.safety.workflow import SafeBOWorkflow
from robotorchan.optim.search_factory import create_search_strategy, list_search_strategies
from robotorchan.optim.strategies import (
    HammingLocalSearchStrategy,
    MixedSpaceStrategy,
    OriginalSpaceStrategy,
    RandomSearchStrategy,
    SobolSearchStrategy,
    TreeEnsembleSearchStrategy,
    propose_bocs_candidate,
    propose_combo_candidate,
    run_bocs_sequential,
    run_combo_sequential,
)
from robotorchan.optim.trust_region import (
    DiscreteTrustRegionState,
    DiscreteTrustRegionStrategy,
    TuRBOState,
    TuRBOStrategy,
    generate_turbo_restart_center,
    generate_turbo_thompson_choices,
    restart_turbo_state,
    turbo_dimension_weights_from_model,
    turbo_mixed_trust_region_bounds,
    turbo_multifidelity_trust_region_bounds,
    turbo_trust_region_bounds,
    update_discrete_trust_region,
    update_turbo_state,
)

__all__ = [
    "BOTORCH_MIXED_OPTIMIZER_CAPABILITIES",
    "BOTORCH_OPTIMIZER_CAPABILITIES",
    "CMAES_OPTIMIZER_CAPABILITIES",
    "DIFFERENTIAL_EVOLUTION_OPTIMIZER_CAPABILITIES",
    "GENETIC_ALGORITHM_OPTIMIZER_CAPABILITIES",
    "HYBRID_OPTIMIZER_CAPABILITIES",
    "MIXED_GENETIC_ALGORITHM_OPTIMIZER_CAPABILITIES",
    "MIXED_NSGA2_OPTIMIZER_CAPABILITIES",
    "NSGA2_OPTIMIZER_CAPABILITIES",
    "OPTIMIZER_CAPABILITIES",
    "PSO_OPTIMIZER_CAPABILITIES",
    "SAMPLING_OPTIMIZER_CAPABILITIES",
    "TORCH_OPTIMIZER_CAPABILITIES",
    "ALEBOStrategy",
    "BAxUSState",
    "BAxUSStrategy",
    "BAxUSThompsonSamplingStrategy",
    "CandidateConstraints",
    "ConstraintHandling",
    "ConstraintHandlingCapabilities",
    "ContextualOptimizer",
    "DiscreteTrustRegionState",
    "DiscreteTrustRegionStrategy",
    "DynamicBOResult",
    "HammingLocalSearchStrategy",
    "HeSBOStrategy",
    "LatentReconstruction",
    "LatentSpaceStrategy",
    "LinearConstraint",
    "MixedSpaceStrategy",
    "MixedVariableSpace",
    "NonlinearConstraint",
    "NonlinearConstraintCallable",
    "OptimizerCapabilities",
    "OptimizerName",
    "OriginalSpaceStrategy",
    "PCAReconstruction",
    "REMBOStrategy",
    "RandomProjectionReconstruction",
    "RandomSearchStrategy",
    "SafeBOWorkflow",
    "SearchResult",
    "SearchStrategy",
    "SobolSearchStrategy",
    "TreeEnsembleSearchStrategy",
    "TuRBOState",
    "TuRBOStrategy",
    "apply_fixed_features",
    "create_model_proposal",
    "create_optimizer",
    "create_search_strategy",
    "gen_augmented_one_shot_initial_conditions",
    "generate_turbo_restart_center",
    "generate_turbo_thompson_choices",
    "get_optimizer_capabilities",
    "hamming_distance",
    "hamming_neighbors",
    "list_model_proposals",
    "list_optimizers",
    "list_search_strategies",
    "make_curve_improvement",
    "optimize_acqf",
    "optimize_acqf_at_time",
    "optimize_acqf_decoupled",
    "optimize_acqf_sequential",
    "optimize_mixed_one_shot_acqf",
    "optimize_profile_acqf",
    "optimize_safe_acqf",
    "propose_bocs_candidate",
    "propose_combo_candidate",
    "propose_safe_expansion",
    "restart_turbo_state",
    "run_bocs_sequential",
    "run_combo_sequential",
    "run_dynamic_bo",
    "select_dynamic_thompson_candidates",
    "turbo_dimension_weights_from_model",
    "turbo_mixed_trust_region_bounds",
    "turbo_multifidelity_trust_region_bounds",
    "turbo_trust_region_bounds",
    "update_baxus_state",
    "update_discrete_trust_region",
    "update_turbo_state",
]
