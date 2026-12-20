"""Active-learning acquisition functions."""

from robotorchan.acquisition.active_learning.bayesian_information import (
    ExperimentalDesignCost,
    RobustExperimentalDesign,
    qBayesianInformationGain,
    qExpectedValueOfSampleInformation,
    qGoalOrientedInformationGain,
    qTwoStageExpectedValueOfSampleInformation,
    qVariationalBayesianInformationGain,
    update_hypothesis_log_weights,
)
from robotorchan.acquisition.active_learning.classification import (
    BALD,
    LatentStraddle,
    MarginUncertainty,
    PredictiveEntropy,
    ProbabilityVariance,
    qBALD,
    qLatentStraddle,
    qMarginUncertainty,
    qPredictiveEntropy,
    qProbabilityVariance,
)
from robotorchan.acquisition.active_learning.epig import (
    ExpectedPredictiveInformationGain,
    qConditionalExpectedPredictiveInformationGain,
    qExpectedPredictiveInformationGain,
    qJointExpectedPredictiveInformationGain,
)
from robotorchan.acquisition.active_learning.joint_entropy import qJointPosteriorEntropy
from robotorchan.acquisition.active_learning.parameter_design import (
    make_calibration_information_gain,
    qGaussianOptimalDesign,
    qGaussianParameterInformationGain,
)
from robotorchan.acquisition.active_learning.particle_information import (
    make_model_discrimination_information_gain,
    make_particle_calibration_information_gain,
    qParticleInformationGain,
    update_gaussian_hypothesis_log_weights,
)
from robotorchan.acquisition.active_learning.randomized_straddle import qRandomizedStraddle
from robotorchan.acquisition.active_learning.straddle import qBoundaryVariance, qStraddle
from robotorchan.acquisition.active_learning.variance import qPosteriorStd, qPosteriorVariance

__all__ = [
    "BALD",
    "ExpectedPredictiveInformationGain",
    "ExperimentalDesignCost",
    "LatentStraddle",
    "MarginUncertainty",
    "PredictiveEntropy",
    "ProbabilityVariance",
    "RobustExperimentalDesign",
    "make_calibration_information_gain",
    "make_model_discrimination_information_gain",
    "make_particle_calibration_information_gain",
    "qBALD",
    "qBayesianInformationGain",
    "qBoundaryVariance",
    "qConditionalExpectedPredictiveInformationGain",
    "qExpectedPredictiveInformationGain",
    "qExpectedValueOfSampleInformation",
    "qGaussianOptimalDesign",
    "qGaussianParameterInformationGain",
    "qGoalOrientedInformationGain",
    "qJointExpectedPredictiveInformationGain",
    "qJointPosteriorEntropy",
    "qLatentStraddle",
    "qMarginUncertainty",
    "qParticleInformationGain",
    "qPosteriorStd",
    "qPosteriorVariance",
    "qPredictiveEntropy",
    "qProbabilityVariance",
    "qRandomizedStraddle",
    "qStraddle",
    "qTwoStageExpectedValueOfSampleInformation",
    "qVariationalBayesianInformationGain",
    "update_gaussian_hypothesis_log_weights",
    "update_hypothesis_log_weights",
]
