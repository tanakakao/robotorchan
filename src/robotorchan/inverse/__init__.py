"""Contracts for inverse problems."""

from robotorchan.inverse.active import make_inverse_variance_reduction
from robotorchan.inverse.likelihood_free import (
    RejectionABCResult,
    SyntheticLikelihoodResult,
    gaussian_synthetic_log_likelihood,
    sample_rejection_abc,
)
from robotorchan.inverse.neural import SBIResult, fit_inverse_sbi
from robotorchan.inverse.optimization import InverseFit, fit_inverse_least_squares, fit_inverse_map
from robotorchan.inverse.posterior import InversePosterior
from robotorchan.inverse.problem import InverseEvaluation, InverseProblem
from robotorchan.inverse.sampling import (
    ChainDiagnostics,
    PyroSamplingResult,
    inverse_chain_diagnostics,
    sample_inverse_pyro,
)
from robotorchan.inverse.smc import TemperedSMCResult, sample_inverse_smc
from robotorchan.inverse.surrogate import BoTorchForward, evaluate_surrogate

__all__ = [
    "BoTorchForward",
    "ChainDiagnostics",
    "InverseEvaluation",
    "InverseFit",
    "InversePosterior",
    "InverseProblem",
    "PyroSamplingResult",
    "RejectionABCResult",
    "SBIResult",
    "SyntheticLikelihoodResult",
    "TemperedSMCResult",
    "evaluate_surrogate",
    "fit_inverse_least_squares",
    "fit_inverse_map",
    "fit_inverse_sbi",
    "gaussian_synthetic_log_likelihood",
    "inverse_chain_diagnostics",
    "make_inverse_variance_reduction",
    "sample_inverse_pyro",
    "sample_inverse_smc",
    "sample_rejection_abc",
]
