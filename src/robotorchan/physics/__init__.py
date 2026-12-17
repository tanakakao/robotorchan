"""Composable physical knowledge for existing probabilistic models."""

from robotorchan.physics.anisotropic import PhysicalAnisotropicKernel
from robotorchan.physics.calibration import (
    CalibrationIdentifiability,
    CalibrationMCMCResult,
    CalibrationPredictiveMoments,
    CalibrationResult,
    CalibrationVIResult,
    GaussianCalibration,
    calibration_identifiability,
    calibration_laplace,
    calibration_posterior_sensitivity,
    calibration_predictive_moments,
    calibration_prior_sensitivity,
    calibration_split_rhat,
    fit_calibration_map,
    fit_calibration_variational,
    gaussian_calibration_log_likelihood,
    sample_calibration_mcmc,
    sample_calibration_prediction,
)
from robotorchan.physics.constrained_gaussian import (
    condition_gaussian_equalities,
    probit_expected_log_likelihood,
    repair_gaussian_covariance,
    sample_truncated_gaussian,
)
from robotorchan.physics.coordinates import AffinePhysicsCoordinates, make_physics_transforms
from robotorchan.physics.data_assimilation.ensemble import (
    EnsembleAssimilationResult,
    ensemble_assimilation,
)
from robotorchan.physics.data_assimilation.extended_kalman import extended_kalman_filter
from robotorchan.physics.data_assimilation.variational import (
    VariationalAssimilationResult,
    variational_assimilation,
)
from robotorchan.physics.derivatives import (
    DerivativeConstantMean,
    DerivativeObservationKernel,
    derivative_inputs,
    derivative_targets,
)
from robotorchan.physics.differential import (
    DifferentialPhysicsMean,
    DirectionalDerivativeRBFKernel,
    differential_inputs,
    extend_differential_inputs,
    mixed_derivative_inputs,
)
from robotorchan.physics.discrepancy import (
    AffinePhysicalLaw,
    ModulatedResidualKernel,
    PhysicalCovarianceKernel,
)
from robotorchan.physics.domain_adaptation import physical_domain_kernel
from robotorchan.physics.equation_learning.calibration import equation_calibration
from robotorchan.physics.equation_learning.discovery import (
    EquationLibrary,
    SparseEquationResult,
    fit_sparse_equations,
    polynomial_equation_library,
)
from robotorchan.physics.equation_learning.dynamics import (
    EquationValidation,
    equation_rollout,
    fit_trajectory_equations,
    physical_rollout,
    select_sparse_equations,
    trajectory_derivative_data,
    validate_equations,
)
from robotorchan.physics.equation_learning.importing import (
    import_equation_coefficients,
    import_symbolic_expression,
)
from robotorchan.physics.equations import (
    local_operator_inputs,
    local_operator_targets,
    robin_operator_inputs,
)
from robotorchan.physics.external_ensemble import ExternalPhysicsEnsemble
from robotorchan.physics.features import DimensionlessFeatures
from robotorchan.physics.green import GreenFunctionKernel, dirichlet_poisson_green_1d
from robotorchan.physics.inequalities import (
    condition_gaussian_inequalities,
    inequality_probability,
    linearize_scalar_constraint,
)
from robotorchan.physics.integral import (
    combine_operator_inputs,
    pad_operator_inputs,
    quadrature_operator_inputs,
    quadrature_operator_targets,
    trapezoid_weights,
)
from robotorchan.physics.kernels import (
    FiniteGroupInvariantKernel,
    PhysicalFeatureKernel,
    PhysicalGibbsKernel,
)
from robotorchan.physics.means import PhysicsMean
from robotorchan.physics.multifidelity import (
    AutoregressiveFidelityLoading,
    FidelityBias,
    autoregressive_fidelity_kernel,
)
from robotorchan.physics.nonlinear_fidelity import (
    NonlinearFidelityModel,
    NonlinearFidelityPredictor,
    nonlinear_fidelity_training_inputs,
)
from robotorchan.physics.online_discrepancy import (
    OnlineDiscrepancyResult,
    sequential_discrepancy_update,
    transition_discrepancy_data,
)
from robotorchan.physics.operators import (
    LinearOperatorKernel,
    LinearOperatorMean,
    linear_operator_inputs,
)
from robotorchan.physics.parameters import PhysicalParameter
from robotorchan.physics.rate_forecast import physical_rate_forecast
from robotorchan.physics.simulator import SimulatorAdapter
from robotorchan.physics.state_space import PhysicalLinearDynamics
from robotorchan.physics.stochastic import (
    SharedLatentResidualKernel,
    independent_product_moments,
    multiply_correction_samples,
    product_expected_log_likelihood,
)
from robotorchan.physics.symbolic import SymbolicPhysicalLaw
from robotorchan.physics.symmetry import (
    FiniteGroupEquivariantKernel,
    RadialEquivariantKernel,
    RadialInvariantKernel,
)
from robotorchan.physics.trajectory_mean import PhysicalTrajectory
from robotorchan.physics.trajectory_uncertainty import physical_trajectory_forecast
from robotorchan.physics.transition import PhysicalTransition
from robotorchan.physics.vector_kernels import CurlFreeRBFKernel, DivergenceFreeRBFKernel

__all__ = [
    "AffinePhysicalLaw",
    "AffinePhysicsCoordinates",
    "AutoregressiveFidelityLoading",
    "CalibrationIdentifiability",
    "CalibrationMCMCResult",
    "CalibrationPredictiveMoments",
    "CalibrationResult",
    "CalibrationVIResult",
    "CurlFreeRBFKernel",
    "DerivativeConstantMean",
    "DerivativeObservationKernel",
    "DifferentialPhysicsMean",
    "DimensionlessFeatures",
    "DirectionalDerivativeRBFKernel",
    "DivergenceFreeRBFKernel",
    "EnsembleAssimilationResult",
    "EquationLibrary",
    "EquationValidation",
    "ExternalPhysicsEnsemble",
    "FidelityBias",
    "FiniteGroupEquivariantKernel",
    "FiniteGroupInvariantKernel",
    "GaussianCalibration",
    "GreenFunctionKernel",
    "LinearOperatorKernel",
    "LinearOperatorMean",
    "ModulatedResidualKernel",
    "NonlinearFidelityModel",
    "NonlinearFidelityPredictor",
    "OnlineDiscrepancyResult",
    "PhysicalAnisotropicKernel",
    "PhysicalCovarianceKernel",
    "PhysicalFeatureKernel",
    "PhysicalGibbsKernel",
    "PhysicalLinearDynamics",
    "PhysicalParameter",
    "PhysicalTrajectory",
    "PhysicalTransition",
    "PhysicsMean",
    "RadialEquivariantKernel",
    "RadialInvariantKernel",
    "SharedLatentResidualKernel",
    "SimulatorAdapter",
    "SparseEquationResult",
    "SymbolicPhysicalLaw",
    "VariationalAssimilationResult",
    "autoregressive_fidelity_kernel",
    "calibration_identifiability",
    "calibration_laplace",
    "calibration_posterior_sensitivity",
    "calibration_predictive_moments",
    "calibration_prior_sensitivity",
    "calibration_split_rhat",
    "combine_operator_inputs",
    "condition_gaussian_equalities",
    "condition_gaussian_inequalities",
    "derivative_inputs",
    "derivative_targets",
    "differential_inputs",
    "dirichlet_poisson_green_1d",
    "ensemble_assimilation",
    "equation_calibration",
    "equation_rollout",
    "extend_differential_inputs",
    "extended_kalman_filter",
    "fit_calibration_map",
    "fit_calibration_variational",
    "fit_sparse_equations",
    "fit_trajectory_equations",
    "gaussian_calibration_log_likelihood",
    "import_equation_coefficients",
    "import_symbolic_expression",
    "independent_product_moments",
    "inequality_probability",
    "linear_operator_inputs",
    "linearize_scalar_constraint",
    "local_operator_inputs",
    "local_operator_targets",
    "make_physics_transforms",
    "mixed_derivative_inputs",
    "multiply_correction_samples",
    "nonlinear_fidelity_training_inputs",
    "pad_operator_inputs",
    "physical_domain_kernel",
    "physical_rate_forecast",
    "physical_rollout",
    "physical_trajectory_forecast",
    "polynomial_equation_library",
    "probit_expected_log_likelihood",
    "product_expected_log_likelihood",
    "quadrature_operator_inputs",
    "quadrature_operator_targets",
    "repair_gaussian_covariance",
    "robin_operator_inputs",
    "sample_calibration_mcmc",
    "sample_calibration_prediction",
    "sample_truncated_gaussian",
    "select_sparse_equations",
    "sequential_discrepancy_update",
    "trajectory_derivative_data",
    "transition_discrepancy_data",
    "trapezoid_weights",
    "validate_equations",
    "variational_assimilation",
]
