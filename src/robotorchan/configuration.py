"""Versioned data-only configuration with explicit component contracts.

Discovery is broader than configuration support. Only explicitly supported
contracts can construct components; runtime references are supplied by trusted
Python callers, never imported or evaluated from configuration text.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ConfigurationError",
    "build_component",
    "check_workflow_config",
    "configuration_schema",
    "list_configurable_components",
    "list_configuration_kinds",
    "validate_config",
]


class ConfigurationError(ValueError):
    """Invalid or unsupported portable configuration."""


@dataclass(frozen=True)
class _Parameter:
    kind: str
    required: bool = False
    runtime_type: str | None = None
    component_kind: str | None = None
    nullable: bool = False
    integer_tensor: bool = False
    choices: tuple[str, ...] = ()


# Portable contracts describe accepted arguments, not duplicate model implementations.
_TENSOR = _Parameter("tensor", True, "tensor")
_OPTIONAL_TENSOR = _Parameter("tensor", runtime_type="tensor", nullable=True)
_LABELS = _Parameter("tensor", True, "tensor", integer_tensor=True)
_INT = _Parameter("integer")
_REQUIRED_INT = _Parameter("integer", True)
_BOOL = _Parameter("boolean")
_NUMBER = _Parameter("number")
_INT_LIST = _Parameter("integer_array")
_REQUIRED_INT_LIST = _Parameter("integer_array", True)


def _component(kind: str, *, required: bool = False) -> _Parameter:
    return _Parameter("component", required, kind, kind, nullable=not required)


_DATA = {"train_X": _TENSOR, "train_Y": _TENSOR}
_TRANSFORMS = {
    "input_transform": _component("input_transform"),
    "outcome_transform": _component("outcome_transform"),
}
_EXACT = {
    **_DATA,
    "train_Yvar": _OPTIONAL_TENSOR,
    "likelihood": _component("likelihood"),
    "mean_module": _component("mean"),
    **_TRANSFORMS,
}
_VARIATIONAL = {
    **_DATA,
    "inducing_points": _Parameter("integer_or_tensor", runtime_type="tensor", nullable=True),
    "learn_inducing_points": _BOOL,
}
_CLASSIFIER = {
    **_VARIATIONAL,
    "train_Y": _LABELS,
    "covar_module": _component("kernel"),
    "num_classes": _REQUIRED_INT,
}
_KERNEL = {
    "ard_num_dims": _INT,
    "active_dims": _INT_LIST,
    "lengthscale_prior": _component("prior"),
}

_ACQ_MODEL = {"model": _component("model", required=True)}
_ANALYTIC = {
    **_ACQ_MODEL,
    "maximize": _BOOL,
    "posterior_transform": _component("posterior_transform"),
}
_MC = {
    **_ACQ_MODEL,
    "sampler": _component("sampler"),
    "objective": _component("objective"),
    "X_pending": _OPTIONAL_TENSOR,
    "posterior_transform": _component("posterior_transform"),
}
_OPTIMIZER = {
    "bounds": _OPTIONAL_TENSOR,
    "q": _INT,
    "num_restarts": _INT,
    "raw_samples": _Parameter("integer", nullable=True),
    "seed": _Parameter("integer", nullable=True),
    "sequential": _BOOL,
    "constraints": _component("constraint"),
    "variable_space": _component("variable_space"),
    "integer_dims": _INT_LIST,
    "categorical_values": _Parameter("categorical_map"),
    "fixed_features": _Parameter("feature_map"),
    "batch_initial_conditions": _OPTIONAL_TENSOR,
    "options": _Parameter("option_map", nullable=True),
    "optimizer_options": _Parameter("option_map", nullable=True),
    "acq_function": _component("acquisition"),
}
_STRATEGY = {
    "bounds": _TENSOR,
    "num_samples": _INT,
    "seed": _Parameter("integer", nullable=True),
}

_CALLABLE = _Parameter("reference", True, "callable")
_MODEL_OR_CALLABLE = _Parameter("model_or_callable", True, "model_or_callable", "model")
_STRING = _Parameter("string")
_REQUIRED_STRING = _Parameter("string", True)
_NUMBER_OR_TENSOR = _Parameter("number_or_tensor", runtime_type="tensor")
_REQUIRED_NUMBER_OR_TENSOR = _Parameter("number_or_tensor", True, "tensor")
_DISTRIBUTION = _component("distribution", required=True)
_ANALYSIS = {
    "model": _MODEL_OR_CALLABLE,
    "output_index": _INT,
    "batch_size": _INT,
}
_SAMPLING = {
    "n_samples": _INT,
    "method": _STRING,
    "seed": _INT,
}
_PARAMETER_DESIGN = {
    "parameter_covariance": _TENSOR,
    "sensitivity_function": _CALLABLE,
    "observation_covariance_function": _CALLABLE,
    "X_pending": _OPTIONAL_TENSOR,
}

_DIRECT_OPTIMIZER = {
    "acq_function": _component("acquisition"),
    "bounds": _OPTIONAL_TENSOR,
    "q": _INT,
    "constraints": _component("constraint"),
    "inequality_constraints": _Parameter("linear_constraints", nullable=True),
    "equality_constraints": _Parameter("linear_constraints", nullable=True),
    "nonlinear_inequality_constraints": _Parameter("nonlinear_constraints", nullable=True),
    "nonlinear_equality_constraints": _Parameter("nonlinear_constraints", nullable=True),
    "nonlinear_equality_tolerance": _NUMBER,
}
_DIRECT_RESTARTS = {
    "num_restarts": _INT,
    "raw_samples": _Parameter("integer", nullable=True),
    "options": _Parameter("option_map", nullable=True),
    "batch_initial_conditions": _OPTIONAL_TENSOR,
}
_DIRECT_SEED = {"seed": _Parameter("integer", nullable=True)}
_DIRECT_FIXED = {"fixed_features": _Parameter("feature_map", nullable=True)}
_DIRECT_SPACE = {"variable_space": _component("variable_space")}
_DIRECT_DISCRETE = {
    "integer_dims": _INT_LIST,
    "categorical_values": _Parameter("categorical_map", nullable=True),
}
_DIRECT_INITIALIZER = {
    "ic_generator": _Parameter("reference", runtime_type="callable", nullable=True),
    "ic_gen_kwargs": _Parameter("option_map", nullable=True),
}
_DIRECT_GA = {
    "population_size": _INT,
    "generations": _INT,
    "elite_fraction": _NUMBER,
    "tournament_size": _INT,
    "crossover_rate": _NUMBER,
    "mutation_rate": _NUMBER,
    "mutation_scale": _NUMBER,
    "equality_tolerance": _NUMBER,
}
_DIRECT_CMA = {
    "population_size": _Parameter("integer", nullable=True),
    "max_generations": _INT,
    "constraint_penalty": _NUMBER,
    "equality_tolerance": _NUMBER,
}
_TEMPORAL_CLOCK = {
    "decision_time": _Parameter("number", True),
    "target_time": _Parameter("number", True),
    "time_dim": _INT,
    "context_indices": _INT_LIST,
    "context": _OPTIONAL_TENSOR,
    "constraints": _component("constraint"),
}
_TEMPORAL_HISTORY = {
    "evaluated_X": _OPTIONAL_TENSOR,
    "pending_X": _OPTIONAL_TENSOR,
    "exclude_previous_times": _BOOL,
}

_REDUCED_TASK = {
    "task_feature": _REQUIRED_INT,
    "task_covar_prior": _component("prior"),
    "output_tasks": _Parameter("integer_array", nullable=True),
    "all_tasks": _Parameter("integer_array", nullable=True),
    "rank": _Parameter("integer", nullable=True),
    "validate_task_values": _BOOL,
}
_REDUCED_KRONECKER = {
    **_DATA,
    **_TRANSFORMS,
    "likelihood": _component("likelihood"),
    "data_covar_module": _component("kernel"),
    "task_covar_prior": _component("prior"),
    "rank": _Parameter("integer", nullable=True),
}
_REDUCED_MIXED = {
    **_DATA,
    **_TRANSFORMS,
    "cat_dims": _REQUIRED_INT_LIST,
    "train_Yvar": _OPTIONAL_TENSOR,
    "likelihood": _component("likelihood"),
    "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
}
_NEURAL_REDUCER = {
    "latent_dim": _REQUIRED_INT,
    "hidden_dims": _INT_LIST,
    "activation": _STRING,
    "standardize": _BOOL,
    "eps": _NUMBER,
    "random_state": _INT,
}
_NEURAL_PRETRAIN = {
    **_NEURAL_REDUCER,
    "epochs": _INT,
    "learning_rate": _NUMBER,
    "weight_decay": _NUMBER,
    "batch_size": _Parameter("integer", nullable=True),
}


def _reduced_family_contract(name: str) -> dict[str, _Parameter]:
    if "Kronecker" in name:
        return dict(_REDUCED_KRONECKER)
    if name.startswith("Mixed"):
        contract = dict(_REDUCED_MIXED)
        if "MultiTask" in name:
            contract.update(_REDUCED_TASK)
            contract["mean_module"] = _component("mean")
        return contract
    contract = {**_EXACT, "covar_module": _component("kernel")}
    if "MultiTask" in name:
        contract.update(_REDUCED_TASK)
    return contract


_HIERARCHICAL_TASK = {**_REDUCED_TASK, "likelihood": _component("likelihood")}

_ROBUST_BINARY = {
    **_VARIATIONAL,
    "train_Y": _LABELS,
    "mean_module": _component("mean"),
    "input_transform": _component("input_transform"),
}
_CLASSIFICATION_DATA = {**_DATA, "train_Y": _LABELS}
_CLASSIFICATION_MIXED = {
    "cat_dims": _REQUIRED_INT_LIST,
    "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
}

_INFINITE_WIDTH_PARAMS = {
    "depth": _INT,
    "weight_variance": _NUMBER,
    "bias_variance": _NUMBER,
    "ard": _BOOL,
    "eps": _NUMBER,
}

_INVERSE_PROBLEM = _component("inverse_problem", required=True)
_INVERSE_POSTERIOR = _component("inverse_posterior", required=True)
_OPTIONAL_CALLABLE = _Parameter("reference", runtime_type="callable", nullable=True)
_OPTIONAL_INT = _Parameter("integer", nullable=True)
_CURVES = _Parameter("reference", True, "functional_data")
_BASIS = _Parameter("reference", runtime_type="functional_basis", nullable=True)
_CONTRACTS = {
    ("functional_study", "FunctionalStudy"): {
        "search_space": _component("search_space", required=True),
        "target": _Parameter("reference", True, "functional_input"),
        "basis": _Parameter("reference", True, "functional_basis"),
        "seed": _INT,
        "n_initial_trials": _INT,
    },
    ("model", "FunctionalInputGP"): {
        "inputs": _Parameter("reference", True, "functional_inputs"),
        "train_Y": _TENSOR,
        "covariates": _OPTIONAL_TENSOR,
        "cat_dims": _INT_LIST,
        "gram": _OPTIONAL_TENSOR,
        "train_Yvar": _OPTIONAL_TENSOR,
    },
    ("model", "FunctionalOutputGP"): {
        "train_X": _TENSOR,
        "outputs": _CURVES,
        "basis": _BASIS,
        "channel": _INT,
        "mean_module": _component("mean"),
        "covar_module": _component("kernel"),
        "data_fidelity": _INT,
        "inducing_points": _VARIATIONAL["inducing_points"],
    },
    ("model", "FunctionToFunctionGP"): {
        "inputs": _Parameter("reference", True, "functional_input"),
        "outputs": _CURVES,
        "covariates": _OPTIONAL_TENSOR,
        "input_basis": _BASIS,
        "output_basis": _BASIS,
        "channel": _INT,
        "mean_module": _component("mean"),
    },
    ("acquisition", "CurveImprovement"): {
        **_ACQ_MODEL,
        "objective": _component("objective", required=True),
        "noisy": _BOOL,
        "sampler": _component("sampler"),
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "CurveKnowledgeGradient"): {
        **_ACQ_MODEL,
        "decisions": _TENSOR,
        "grid": _TENSOR,
        "target": _TENSOR,
        "noise_variance": _REQUIRED_NUMBER_OR_TENSOR,
        "cost": _NUMBER,
        "mask": _Parameter("reference", runtime_type="tensor", nullable=True),
        "fantasies": _INT,
        "seed": _INT,
    },
    ("acquisition", "qFunctionalVariance"): {
        **_ACQ_MODEL,
        "grid": _OPTIONAL_TENSOR,
        "reference_points": _OPTIONAL_TENSOR,
        "reference_weights": _OPTIONAL_TENSOR,
        "channel_weights": _OPTIONAL_TENSOR,
        "coordinates": _BOOL,
        "noise_variance": _REQUIRED_NUMBER_OR_TENSOR,
        "cost": _NUMBER_OR_TENSOR,
        "X_pending": _OPTIONAL_TENSOR,
        "X_evaluation_mask": _Parameter("reference", runtime_type="tensor", nullable=True),
        "pending_mask": _Parameter("reference", runtime_type="tensor", nullable=True),
    },
    ("input_reducer", "PCAInputReducer"): {"n_components": _REQUIRED_INT, "center": _BOOL},
    ("input_reducer", "PLSInputReducer"): {
        "n_components": _REQUIRED_INT,
        "center": _BOOL,
        "eps": _NUMBER,
    },
    ("input_reducer", "RandomProjectionInputReducer"): {
        "n_components": _REQUIRED_INT,
        "random_state": _INT,
    },
    ("output_reducer", "OutputPCAReducer"): {"n_components": _REQUIRED_INT, "center": _BOOL},
    ("output_reducer", "OutputPLSReducer"): {
        "n_components": _REQUIRED_INT,
        "center": _BOOL,
        "eps": _NUMBER,
    },
    ("model", "ReducedGP"): {
        **_EXACT,
        "covar_module": _component("kernel"),
        "input_reducer": _component("input_reducer"),
        "output_reducer": _component("output_reducer"),
    },
    **{
        ("model", name): {
            **_reduced_family_contract(name),
            "input_reducer": _component("input_reducer", required=True),
        }
        for name in ("MixedReducedGP", "ReducedMultiTaskGP", "MixedReducedMultiTaskGP")
    },
    ("model", "ReducedKroneckerMultiTaskGP"): {
        **_REDUCED_KRONECKER,
        "input_reducer": _component("input_reducer", required=True),
    },
    ("model", "MixedReducedKroneckerMultiTaskGP"): {
        **{key: value for key, value in _REDUCED_KRONECKER.items() if key != "data_covar_module"},
        "cat_dims": _REQUIRED_INT_LIST,
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
        "input_reducer": _component("input_reducer", required=True),
    },
    **{
        ("model", name): {
            **_CLASSIFICATION_DATA,
            "num_classes": _REQUIRED_INT,
            "input_reducer": _component("input_reducer", required=True),
        }
        for name in ("ReducedMulticlassGPClassifier", "ReducedOrdinalGPClassifier")
    },
    **{
        ("model", name): {
            "model": _Parameter("reference", True, "torch_module"),
            "calibrator": _Parameter("reference", True, "probability_calibrator"),
        }
        for name in (
            "CalibratedBinaryClassifier",
            "CalibratedMulticlassClassifier",
            "CalibratedOrdinalClassifier",
        )
    },
    ("model", "ReducedBinarySingleTaskGPClassifier"): {
        **_CLASSIFICATION_DATA,
        "input_reducer": _component("input_reducer", required=True),
    },
    ("model", "ModelListGP"): {
        "models": _Parameter("component_array", True, "model", "model"),
    },
    ("model", "ClassificationModelList"): {
        "models": _Parameter("component_array", True, "model", "model"),
    },
    ("model", "HeterogeneousModel"): {
        "models": _Parameter("component_array", True, "torch_module", "model"),
        "names": _Parameter("nullable_string_array", nullable=True),
        "output_names": _Parameter("nullable_string_array", nullable=True),
    },
    ("model", "GPBinaryClassificationEnsemble"): {
        "members": _Parameter("component_array", True, "torch_module", "model"),
    },
    **{
        ("model", name): {
            "members": _Parameter("component_array", True, "torch_module", "model"),
            "weights": _OPTIONAL_TENSOR,
        }
        for name in (
            "HeterogeneousBinaryClassificationEnsemble",
            "MulticlassClassificationEnsemble",
            "OrdinalClassificationEnsemble",
        )
    },
    **{
        ("model", name): {
            **_CLASSIFICATION_DATA,
            "n_members": _INT,
            "random_state": _Parameter("integer", nullable=True),
            **({"num_classes": _REQUIRED_INT} if "Binary" not in name else {}),
        }
        for name in (
            "BootstrapGradientBoostingBinaryClassifier",
            "BootstrapMulticlassClassificationEnsemble",
            "BootstrapGradientBoostingMulticlassClassifier",
            "BootstrapGradientBoostingOrdinalClassifier",
        )
    },
    **{
        ("model", name): {
            **_DATA,
            **_TRANSFORMS,
            "n_components": _REQUIRED_INT,
            "train_Yvar": _OPTIONAL_TENSOR,
            "iteration_fidelity": _Parameter("integer", nullable=True),
            "data_fidelities": _Parameter("integer_array", nullable=True),
            "linear_truncated": _BOOL,
            "nu": _NUMBER,
            "likelihood": _component("likelihood"),
            **(
                {"random_state": _INT} if name.startswith("RandomProjection") else {"center": _BOOL}
            ),
        }
        for name in ("PCAMultiFidelityGP", "PLSMultiFidelityGP", "RandomProjectionMultiFidelityGP")
    },
    ("model", "MixedPairwiseGP"): {
        "datapoints": _TENSOR,
        "comparisons": _LABELS,
        "cat_dims": _REQUIRED_INT_LIST,
        "likelihood": _Parameter("reference", runtime_type="pairwise_likelihood", nullable=True),
        "input_transform": _component("input_transform"),
        "jitter": _NUMBER,
        "xtol": _Parameter("number", nullable=True),
        "consolidate_rtol": _NUMBER,
        "consolidate_atol": _NUMBER,
        "maxfev": _Parameter("integer", nullable=True),
    },
    ("model", "MixedSingleTaskVariationalGP"): {
        **_VARIATIONAL,
        **_TRANSFORMS,
        "train_Y": _OPTIONAL_TENSOR,
        "cat_dims": _REQUIRED_INT_LIST,
        "likelihood": _component("likelihood"),
        "num_outputs": _INT,
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
        "mean_module": _component("mean"),
    },
    **{
        ("model", name): {
            **_VARIATIONAL,
            "train_Y": _LABELS,
            "num_classes": _REQUIRED_INT,
            "lengthscale_floor": _NUMBER,
            **({"cat_dims": _REQUIRED_INT_LIST} if name.startswith("Mixed") else {}),
        }
        for name in (
            "NonstationaryMulticlassGPClassifier",
            "NonstationaryOrdinalGPClassifier",
            "MixedNonstationaryMulticlassGPClassifier",
            "MixedNonstationaryOrdinalGPClassifier",
        )
    },
    **{
        ("model", name): {
            **_CLASSIFICATION_DATA,
            "num_classes": _REQUIRED_INT,
            "latent_dim": _REQUIRED_INT,
            "hidden_dims": _INT_LIST,
            "activation": _STRING,
            "standardize": _BOOL,
            "eps": _NUMBER,
            "random_state": _INT,
            "feature_extractor": _Parameter(
                "reference", runtime_type="torch_module", nullable=True
            ),
        }
        for name in ("JointEncoderMulticlassGPClassifier", "JointEncoderOrdinalGPClassifier")
    },
    **{
        ("model", name): {
            **(_ROBUST_BINARY if "Binary" in name else _CLASSIFICATION_DATA),
            "learn_inducing_points": _BOOL,
            **({"num_classes": _REQUIRED_INT} if "Binary" not in name else {}),
            **(
                {
                    "group_feature": _REQUIRED_INT,
                    "subgroup_feature": _REQUIRED_INT,
                    "group_rank": _Parameter("integer", nullable=True),
                    "subgroup_rank": _Parameter("integer", nullable=True),
                }
                if name.startswith("Hierarchical")
                else {
                    "context_feature": _REQUIRED_INT,
                    "rank": _Parameter("integer", nullable=True),
                }
            ),
        }
        for name in (
            "ContextualBinaryGPClassifier",
            "ContextualMulticlassGPClassifier",
            "ContextualOrdinalGPClassifier",
            "HierarchicalBinaryGPClassifier",
            "HierarchicalMulticlassGPClassifier",
            "HierarchicalOrdinalGPClassifier",
        )
    },
    ("model", "InfiniteWidthBNNGP"): {
        **_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "train_Yvar": _OPTIONAL_TENSOR,
    },
    ("model", "InfiniteWidthBNNMultiTaskGP"): {
        **_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "train_Yvar": _OPTIONAL_TENSOR,
        "task_feature": _REQUIRED_INT,
        "rank": _Parameter("integer", nullable=True),
    },
    ("model", "InfiniteWidthBNNKroneckerMultiTaskGP"): {
        **_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "rank": _Parameter("integer", nullable=True),
    },
    ("model", "InfiniteWidthBNNBinaryGPClassifier"): {
        **_CLASSIFICATION_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "inducing_points": _VARIATIONAL["inducing_points"],
        "learn_inducing_points": _BOOL,
        "mean_module": _component("mean"),
        "input_transform": _component("input_transform"),
    },
    ("model", "InfiniteWidthBNNMulticlassGPClassifier"): {
        **_CLASSIFICATION_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "num_classes": _REQUIRED_INT,
    },
    ("model", "InfiniteWidthBNNOrdinalGPClassifier"): {
        **_CLASSIFICATION_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "num_classes": _REQUIRED_INT,
    },
    ("model", "MixedInfiniteWidthBNNGP"): {
        **_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "cat_dims": _REQUIRED_INT_LIST,
        "train_Yvar": _OPTIONAL_TENSOR,
    },
    ("model", "MixedInfiniteWidthBNNMultiTaskGP"): {
        **_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "cat_dims": _REQUIRED_INT_LIST,
        "train_Yvar": _OPTIONAL_TENSOR,
        "task_feature": _REQUIRED_INT,
        "rank": _Parameter("integer", nullable=True),
    },
    ("model", "MixedInfiniteWidthBNNKroneckerMultiTaskGP"): {
        **_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "cat_dims": _REQUIRED_INT_LIST,
        "rank": _Parameter("integer", nullable=True),
    },
    ("model", "MixedInfiniteWidthBNNBinaryGPClassifier"): {
        **_CLASSIFICATION_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "cat_dims": _REQUIRED_INT_LIST,
        "inducing_points": _VARIATIONAL["inducing_points"],
        "learn_inducing_points": _BOOL,
        "mean_module": _component("mean"),
        "input_transform": _component("input_transform"),
    },
    ("model", "MixedInfiniteWidthBNNMulticlassGPClassifier"): {
        **_CLASSIFICATION_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "cat_dims": _REQUIRED_INT_LIST,
        "num_classes": _REQUIRED_INT,
        "learn_inducing_points": _BOOL,
    },
    ("model", "MixedInfiniteWidthBNNOrdinalGPClassifier"): {
        **_CLASSIFICATION_DATA,
        **_INFINITE_WIDTH_PARAMS,
        "cat_dims": _REQUIRED_INT_LIST,
        "num_classes": _REQUIRED_INT,
        "learn_inducing_points": _BOOL,
    },
    ("model", "SpectralMixtureMultiTaskGP"): {
        **_DATA,
        "num_mixtures": _INT,
        "initialization": _STRING,
        "train_Yvar": _OPTIONAL_TENSOR,
        "task_feature": _REQUIRED_INT,
        "rank": _Parameter("integer", nullable=True),
    },
    ("model", "SpectralMixtureKroneckerMultiTaskGP"): {
        **_DATA,
        "num_mixtures": _INT,
        "initialization": _STRING,
        "rank": _Parameter("integer", nullable=True),
        **_TRANSFORMS,
        "likelihood": _component("likelihood"),
    },
    ("model", "SpectralMixtureBinaryGPClassifier"): {
        **_CLASSIFICATION_DATA,
        "num_mixtures": _INT,
        "inducing_points": _VARIATIONAL["inducing_points"],
        "learn_inducing_points": _BOOL,
        "mean_module": _component("mean"),
        "input_transform": _component("input_transform"),
    },
    ("model", "SpectralMixtureMulticlassGPClassifier"): {
        **_CLASSIFICATION_DATA,
        "num_mixtures": _INT,
        "num_classes": _REQUIRED_INT,
        "inducing_points": _VARIATIONAL["inducing_points"],
        "learn_inducing_points": _BOOL,
    },
    ("model", "SpectralMixtureOrdinalGPClassifier"): {
        **_CLASSIFICATION_DATA,
        "num_mixtures": _INT,
        "num_classes": _REQUIRED_INT,
        "inducing_points": _VARIATIONAL["inducing_points"],
        "learn_inducing_points": _BOOL,
    },
    ("model", "MixedSpectralMixtureGP"): {
        **_DATA,
        "num_mixtures": _INT,
        "initialization": _STRING,
        "cat_dims": _REQUIRED_INT_LIST,
        "train_Yvar": _OPTIONAL_TENSOR,
    },
    ("model", "MixedSpectralMixtureMultiTaskGP"): {
        **_DATA,
        "num_mixtures": _INT,
        "initialization": _STRING,
        "cat_dims": _REQUIRED_INT_LIST,
        "train_Yvar": _OPTIONAL_TENSOR,
        "task_feature": _REQUIRED_INT,
        "rank": _Parameter("integer", nullable=True),
    },
    ("model", "MixedSpectralMixtureKroneckerMultiTaskGP"): {
        **_DATA,
        "num_mixtures": _INT,
        "initialization": _STRING,
        "cat_dims": _REQUIRED_INT_LIST,
        "rank": _Parameter("integer", nullable=True),
        **_TRANSFORMS,
        "likelihood": _component("likelihood"),
    },
    ("model", "MixedSpectralMixtureBinaryGPClassifier"): {
        **_CLASSIFICATION_DATA,
        "num_mixtures": _INT,
        "cat_dims": _REQUIRED_INT_LIST,
        "inducing_points": _VARIATIONAL["inducing_points"],
        "learn_inducing_points": _BOOL,
        "mean_module": _component("mean"),
        "input_transform": _component("input_transform"),
    },
    ("model", "MixedSpectralMixtureMulticlassGPClassifier"): {
        **_CLASSIFICATION_DATA,
        "num_mixtures": _INT,
        "cat_dims": _REQUIRED_INT_LIST,
        "num_classes": _REQUIRED_INT,
        "inducing_points": _VARIATIONAL["inducing_points"],
        "learn_inducing_points": _BOOL,
    },
    ("model", "MixedSpectralMixtureOrdinalGPClassifier"): {
        **_CLASSIFICATION_DATA,
        "num_mixtures": _INT,
        "cat_dims": _REQUIRED_INT_LIST,
        "num_classes": _REQUIRED_INT,
        "inducing_points": _VARIATIONAL["inducing_points"],
        "learn_inducing_points": _BOOL,
    },
    **{
        ("model", name): {
            **_CLASSIFICATION_DATA,
            "n_components": _REQUIRED_INT,
            **({"num_classes": _REQUIRED_INT} if "Binary" not in name else {}),
            **(
                {"random_state": _INT} if name.startswith("RandomProjection") else {"center": _BOOL}
            ),
            **({"eps": _NUMBER} if name.startswith("PLS") else {}),
        }
        for name in (
            "PCABinarySingleTaskGPClassifier",
            "PLSBinarySingleTaskGPClassifier",
            "RandomProjectionBinarySingleTaskGPClassifier",
            "PCAMulticlassGPClassifier",
            "PCAOrdinalGPClassifier",
            "PLSMulticlassGPClassifier",
            "PLSOrdinalGPClassifier",
            "RandomProjectionMulticlassGPClassifier",
            "RandomProjectionOrdinalGPClassifier",
        )
    },
    ("model", "JointEncoderBinaryGPClassifier"): {
        **_CLASSIFICATION_DATA,
        **_NEURAL_REDUCER,
    },
    **{
        ("model", name): {
            **(
                {**_ROBUST_BINARY, "covar_module": _component("kernel")}
                if "Binary" in name
                else _CLASSIFIER
            ),
        }
        for name in (
            "ContinuousUncertainInputBinarySingleTaskGPClassifier",
            "ContinuousUncertainInputMulticlassGPClassifier",
            "ContinuousUncertainInputOrdinalGPClassifier",
        )
    },
    **{
        ("model", name): {
            **_VARIATIONAL,
            "train_Y": _LABELS,
            **_CLASSIFICATION_MIXED,
            **(
                {
                    "mean_module": _component("mean"),
                    "input_transform": _component("input_transform"),
                }
                if "Binary" in name
                else {"num_classes": _REQUIRED_INT}
            ),
            **(
                {"uncertain_cat_dim": _REQUIRED_INT}
                if name.startswith("UncertainCategorical")
                else {}
            ),
        }
        for name in (
            "MixedBinarySingleTaskGPClassifier",
            "MixedMulticlassSingleTaskGPClassifier",
            "MixedOrdinalSingleTaskGPClassifier",
            "UncertainCategoricalBinarySingleTaskGPClassifier",
            "UncertainCategoricalMulticlassGPClassifier",
            "UncertainCategoricalOrdinalGPClassifier",
        )
    },
    **{
        ("model", name): {
            **_CLASSIFICATION_DATA,
            "rank": _Parameter("integer", nullable=True),
            **({"num_classes": _REQUIRED_INT} if "Binary" not in name else {}),
            **(
                {
                    "task_feature": _REQUIRED_INT,
                    "learn_inducing_points": _BOOL,
                }
                if not name.startswith("Kronecker")
                else {}
            ),
            **(
                {
                    "inducing_points": _VARIATIONAL["inducing_points"],
                    "mean_module": _component("mean"),
                    "input_transform": _component("input_transform"),
                }
                if name == "MultiTaskBinaryGPClassifier"
                else {}
            ),
        }
        for name in (
            "MultiTaskBinaryGPClassifier",
            "MultiTaskMulticlassGPClassifier",
            "MultiTaskOrdinalGPClassifier",
            "KroneckerMultiTaskBinaryGPClassifier",
            "KroneckerMultiTaskMulticlassGPClassifier",
            "KroneckerMultiTaskOrdinalGPClassifier",
        )
    },
    **{
        ("model", name): {
            **_CLASSIFICATION_DATA,
            "projection": _OPTIONAL_TENSOR,
            **({"num_classes": _REQUIRED_INT} if "Binary" not in name else {}),
        }
        for name in (
            "ALEBOBinarySingleTaskGPClassifier",
            "ALEBOMulticlassGPClassifier",
            "ALEBOOrdinalGPClassifier",
        )
    },
    ("model", "ContaminatedBinarySingleTaskGPClassifier"): {
        **_ROBUST_BINARY,
        "covar_module": _component("kernel"),
        "contamination_probability": _NUMBER,
        "contaminant_positive_probability": _NUMBER,
        "learn_contamination_probability": _BOOL,
    },
    ("model", "InputDependentLabelNoiseBinarySingleTaskGPClassifier"): {
        **_ROBUST_BINARY,
        "covar_module": _component("kernel"),
        "noise_rate_model": _CALLABLE,
        "max_flip_probability": _NUMBER,
    },
    ("model", "LabelNoiseBinarySingleTaskGPClassifier"): {
        **_ROBUST_BINARY,
        "covar_module": _component("kernel"),
        "flip_probability": _Parameter("number", nullable=True),
        "false_positive_rate": _NUMBER,
        "false_negative_rate": _NUMBER,
        "learn_flip_probabilities": _BOOL,
    },
    ("model", "NonstationaryBinarySingleTaskGPClassifier"): {
        **_ROBUST_BINARY,
        "lengthscale_floor": _NUMBER,
    },
    ("model", "MixedNonstationaryBinarySingleTaskGPClassifier"): {
        **_ROBUST_BINARY,
        "cat_dims": _REQUIRED_INT_LIST,
        "lengthscale_floor": _NUMBER,
    },
    ("model", "NonstationaryMultiTaskBinaryGPClassifier"): {
        **_VARIATIONAL,
        "train_Y": _LABELS,
        "task_feature": _REQUIRED_INT,
        "rank": _Parameter("integer", nullable=True),
        "lengthscale_floor": _NUMBER,
    },
    ("model", "ReplicateLabelBinarySingleTaskGPClassifier"): {
        **_ROBUST_BINARY,
        "covar_module": _component("kernel"),
    },
    **{
        ("model", name): {
            **_DATA,
            "train_Y": _LABELS,
            "num_classes": _REQUIRED_INT,
            **(
                {
                    "contamination_probability": _NUMBER,
                    "contaminant_distribution": _OPTIONAL_TENSOR,
                }
                if name.startswith("Contaminated")
                else {
                    "flip_probability": _NUMBER,
                    "transition_matrix": _OPTIONAL_TENSOR,
                }
            ),
        }
        for name in (
            "LabelNoiseOrdinalGPClassifier",
            "LabelNoiseMulticlassGPClassifier",
            "ContaminatedMulticlassGPClassifier",
            "ContaminatedOrdinalGPClassifier",
        )
    },
    ("model", "NGBoostSurrogate"): {
        **_DATA,
        "random_state": _Parameter("integer", nullable=True),
        "n_estimators": _INT,
        "learning_rate": _NUMBER,
        "minibatch_frac": _NUMBER,
        "col_sample": _NUMBER,
        "verbose": _BOOL,
    },
    **{
        ("model", name): {
            **_DATA,
            "train_Yvar": _Parameter("tensor", True, "tensor", nullable=True),
            "decomposition": _Parameter("index_map", True),
            **(
                {
                    "train_embedding": _BOOL,
                    "cat_feature_dict": _Parameter("option_map", nullable=True),
                    "embs_feature_dict": _Parameter("option_map", nullable=True),
                    "embs_dim_list": _Parameter("integer_array", nullable=True),
                    "context_weight_dict": _Parameter("option_map", nullable=True),
                }
                if name == "LCEAGP"
                else {}
            ),
        }
        for name in ("SACGP", "LCEAGP")
    },
    **{
        ("model", name): {
            **_TRANSFORMS,
            "train_Xs": _Parameter("tensor_list", True),
            "train_Ys": _Parameter("tensor_list", True),
            "train_Yvars": _Parameter("tensor_list", True, nullable=True),
            "feature_indices": _Parameter("index_lists", True),
            "full_feature_dim": _REQUIRED_INT,
            "rank": _Parameter("integer", nullable=True),
            "use_saas_prior": _BOOL,
            "use_combinatorial_kernel": _BOOL,
            "all_tasks": _Parameter("integer_array", nullable=True),
            "validate_task_values": _BOOL,
            **({"cat_dims": _REQUIRED_INT_LIST} if name.startswith("Mixed") else {}),
        }
        for name in ("HeterogeneousMTGP", "MixedHeterogeneousMTGP")
    },
    ("kernel", "ModulatedResidualKernel"): {
        "base_kernel": _component("kernel", required=True),
        "weight": _CALLABLE,
        "coordinates": _component("coordinates"),
    },
    ("kernel", "PhysicalCovarianceKernel"): {
        "covariance": _CALLABLE,
        "coordinates": _component("coordinates"),
    },
    ("kernel", "FunctionalKernel"): {
        "grid": _OPTIONAL_TENSOR,
        "gram": _OPTIONAL_TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "derivative_scale": _NUMBER,
        "base_kernel": _component("kernel"),
        "active_dims": _INT_LIST,
    },
    ("kernel", "PhysicalAnisotropicKernel"): {
        "local_factor": _CALLABLE,
        "coordinates": _component("coordinates"),
    },
    ("kernel", "GreenFunctionKernel"): {
        "forcing_kernel": _component("kernel", required=True),
        "response": _CALLABLE,
        "nodes": _TENSOR,
        "weights": _TENSOR,
        "coordinates": _component("coordinates"),
    },
    **{
        ("kernel", name): {
            "spatial_dim": _REQUIRED_INT,
            "coordinates": _component("coordinates"),
        }
        for name in ("CurlFreeRBFKernel", "DivergenceFreeRBFKernel")
    },
    **{
        ("model", name): {
            **_DATA,
            **_TRANSFORMS,
            "covar_module": _component("kernel"),
            "likelihood": _component("likelihood"),
            "mean_module": _component("mean"),
            "second_order": _BOOL,
            **(
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "categorical_values": _Parameter("categorical_map", nullable=True),
                }
                if name.startswith("Mixed")
                else {}
            ),
        }
        for name in ("OrthogonalAdditiveGP", "MixedOrthogonalAdditiveGP")
    },
    **{
        ("model", name): {
            **_EXACT,
            "covar_module": _component("kernel"),
            "task_feature": _REQUIRED_INT,
            "context_cat_feature": _OPTIONAL_TENSOR,
            "context_emb_feature": _OPTIONAL_TENSOR,
            "embs_dim_list": _Parameter("integer_array", nullable=True),
            "output_tasks": _Parameter("integer_array", nullable=True),
            "all_tasks": _Parameter("integer_array", nullable=True),
            **({"cat_dims": _REQUIRED_INT_LIST} if name.startswith("Mixed") else {}),
        }
        for name in ("LCEMGP", "MixedLCEMGP")
    },
    **{
        ("model", name): {
            **_DATA,
            **_TRANSFORMS,
            "train_Yvar": _OPTIONAL_TENSOR,
            "hierarchical_dependencies": _Parameter("hierarchy_map", True),
            "eval_hierarchical_features": _BOOL,
            "separate_hierarchical_features": _BOOL,
            "use_saas_prior": _BOOL,
            "use_outputscale": _BOOL,
            **(_HIERARCHICAL_TASK if "MultiTask" in name else {}),
            **({"cat_dims": _REQUIRED_INT_LIST} if name.startswith("Mixed") else {}),
        }
        for name in (
            "HierarchicalConditionalKernelGP",
            "MixedHierarchicalConditionalKernelGP",
            "HierarchicalConditionalKernelMultiTaskGP",
            "MixedHierarchicalConditionalKernelMultiTaskGP",
        )
    },
    **{
        ("model", name): {
            **_DATA,
            **_TRANSFORMS,
            "likelihood": _component("likelihood"),
            "covar_modules": _Parameter("component_array", False, "kernel", "kernel", True),
            "num_latent_dims": _Parameter("integer_array", nullable=True),
            "learn_latent_pars": _BOOL,
            "latent_init": _STRING,
            **(
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "cont_kernel_factory": _Parameter(
                        "reference", runtime_type="callable", nullable=True
                    ),
                }
                if name.startswith("Mixed")
                else {}
            ),
        }
        for name in ("HigherOrderGP", "MixedHigherOrderGP")
    },
    ("model", "KroneckerMultiTaskGP"): {
        **_REDUCED_KRONECKER,
        "posterior_mode": _STRING,
    },
    ("model", "MixedKroneckerMultiTaskGP"): {
        **_DATA,
        **_TRANSFORMS,
        "cat_dims": _REQUIRED_INT_LIST,
        "likelihood": _component("likelihood"),
        "task_covar_prior": _component("prior"),
        "rank": _Parameter("integer", nullable=True),
        "posterior_mode": _STRING,
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "BOCSSurrogate"): {
        **_DATA,
        "prior_precision": _NUMBER,
        "noise_variance": _NUMBER,
    },
    ("model", "COMBOSurrogate"): {**_DATA, "train_Yvar": _OPTIONAL_TENSOR},
    **{
        ("model", name): {
            **_DATA,
            **_TRANSFORMS,
            "train_Yvar": _OPTIONAL_TENSOR,
            **(
                {
                    "task_feature": _REQUIRED_INT,
                    "output_tasks": _Parameter("integer_array", nullable=True),
                    "rank": _Parameter("integer", nullable=True),
                    "all_tasks": _Parameter("integer_array", nullable=True),
                    "validate_task_values": _BOOL,
                }
                if "MultiTask" in name
                else {
                    "use_input_warping": _BOOL,
                    "indices_to_warp": _Parameter("integer_array", nullable=True),
                }
            ),
            **(
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "categorical_values": _Parameter("categorical_map", nullable=True),
                }
                if name.startswith("Mixed")
                else {}
            ),
        }
        for name in (
            "SaasFullyBayesianSingleTaskGP",
            "SaasFullyBayesianMultiTaskGP",
            "MixedSaasFullyBayesianSingleTaskGP",
            "MixedSaasFullyBayesianMultiTaskGP",
        )
    },
    ("model", "ALEBOGP"): {
        **_DATA,
        "train_Yvar": _TENSOR,
        "projection": _OPTIONAL_TENSOR,
    },
    **{
        ("model", name): {
            **_DATA,
            "train_Y": _LABELS,
            **({"tau": _NUMBER} if name.startswith("MapSaas") else {"global_scale": _NUMBER}),
            **(
                {"input_transform": _component("input_transform")}
                if "Binary" in name
                else {"num_classes": _REQUIRED_INT}
            ),
        }
        for name in (
            "MapSaasBinarySingleTaskGPClassifier",
            "SaasBinarySingleTaskGPClassifier",
            "MapSaasMulticlassGPClassifier",
            "MapSaasOrdinalGPClassifier",
            "SaasMulticlassGPClassifier",
            "SaasOrdinalGPClassifier",
        )
    },
    **{
        ("model", name): {
            **_VARIATIONAL,
            "train_Y": _LABELS,
            "iteration_fidelity": _Parameter("integer", nullable=True),
            "data_fidelities": _Parameter("integer_array", nullable=True),
            "linear_truncated": _BOOL,
            "nu": _NUMBER,
            **(
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "cont_kernel_factory": _Parameter(
                        "reference", runtime_type="callable", nullable=True
                    ),
                }
                if name.startswith("Mixed")
                else {"covar_module": _component("kernel")}
            ),
            **(
                {
                    "mean_module": _component("mean"),
                    "input_transform": _component("input_transform"),
                }
                if "Binary" in name
                else {"num_classes": _REQUIRED_INT}
            ),
        }
        for name in (
            "MultiFidelityBinaryGPClassifier",
            "MixedMultiFidelityBinaryGPClassifier",
            "MultiFidelityMulticlassGPClassifier",
            "MixedMultiFidelityMulticlassGPClassifier",
            "MultiFidelityOrdinalGPClassifier",
            "MixedMultiFidelityOrdinalGPClassifier",
        )
    },
    **{
        ("model", name): {
            **_DATA,
            **_TRANSFORMS,
            "train_T": _TENSOR,
            "likelihood": _component("likelihood"),
            "mean_module_X": _component("mean"),
            "mean_module_T": _component("mean"),
            "covar_module_T": _component("kernel"),
            **(
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "cont_kernel_factory": _Parameter(
                        "reference", runtime_type="callable", nullable=True
                    ),
                }
                if name.startswith("Mixed")
                else {"covar_module_X": _component("kernel")}
            ),
        }
        for name in ("LatentKroneckerGP", "MixedLatentKroneckerGP")
    },
    **{
        ("model", name): {
            **_reduced_family_contract(name),
            "n_components": _REQUIRED_INT,
            **({"random_state": _INT} if "RandomProjection" in name else {"center": _BOOL}),
            **({"eps": _NUMBER} if "PLS" in name else {}),
        }
        for name in (
            "MixedPCAGP",
            "MixedPLSGP",
            "MixedRandomProjectionGP",
            "PCAMultiTaskGP",
            "PCAKroneckerMultiTaskGP",
            "PLSMultiTaskGP",
            "PLSKroneckerMultiTaskGP",
            "RandomProjectionMultiTaskGP",
            "RandomProjectionKroneckerMultiTaskGP",
        )
    },
    **{
        ("model", name): {
            **_reduced_family_contract(name),
            **_NEURAL_PRETRAIN,
            **({"beta": _NUMBER} if "VAE" in name else {}),
            **(
                {"supervised_weight": _NUMBER, "standardize_y": _BOOL}
                if "Supervised" in name
                else {}
            ),
        }
        for name in (
            "AutoEncoderGP",
            "MixedAutoEncoderGP",
            "AutoEncoderMultiTaskGP",
            "AutoEncoderKroneckerMultiTaskGP",
            "VAEGP",
            "MixedVAEGP",
            "VAEMultiTaskGP",
            "VAEKroneckerMultiTaskGP",
            "SupervisedAutoEncoderGP",
            "MixedSupervisedAutoEncoderGP",
            "SupervisedAutoEncoderMultiTaskGP",
            "SupervisedAutoEncoderKroneckerMultiTaskGP",
            "SupervisedVAEGP",
            "MixedSupervisedVAEGP",
            "SupervisedVAEMultiTaskGP",
            "SupervisedVAEKroneckerMultiTaskGP",
        )
    },
    **{
        ("model", name): {
            **_reduced_family_contract(name),
            **_NEURAL_REDUCER,
            **(
                {"reconstruction_weight": _NUMBER}
                if "HybridAutoEncoder" in name or "JointVAE" in name
                else {}
            ),
            **({"beta": _NUMBER} if "JointVAE" in name else {}),
        }
        for name in (
            "JointEncoderMultiTaskGP",
            "JointEncoderKroneckerMultiTaskGP",
            "MixedJointEncoderMultiTaskGP",
            "HybridAutoEncoderMultiTaskGP",
            "HybridAutoEncoderKroneckerMultiTaskGP",
            "JointVAEMultiTaskGP",
            "JointVAEKroneckerMultiTaskGP",
            "JointVAEGP",
            "MixedJointVAEGP",
        )
    },
    ("optimizer", "optimize_acqf_botorch"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_RESTARTS,
        **_DIRECT_FIXED,
        **_DIRECT_INITIALIZER,
        "sequential": _BOOL,
    },
    ("optimizer", "optimize_acqf_mixed_botorch"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_RESTARTS,
        **_DIRECT_INITIALIZER,
        "fixed_features_list": _Parameter("feature_map_array"),
    },
    ("optimizer", "optimize_acqf_cmaes"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_CMA,
        **_DIRECT_SEED,
        "sigma": _NUMBER,
        "options": _Parameter("option_map", nullable=True),
    },
    ("optimizer", "optimize_acqf_mixed_cmaes"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_CMA,
        **_DIRECT_SEED,
        **_DIRECT_FIXED,
        **_DIRECT_SPACE,
    },
    ("optimizer", "optimize_acqf_de"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_SEED,
        **_DIRECT_FIXED,
        **_DIRECT_SPACE,
        **_DIRECT_DISCRETE,
        "options": _Parameter("option_map", nullable=True),
        "constraint_penalty": _NUMBER,
        "equality_tolerance": _NUMBER,
    },
    ("optimizer", "optimize_acqf_ga"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_GA,
        **_DIRECT_SEED,
        **_DIRECT_FIXED,
    },
    ("optimizer", "optimize_acqf_mixed_ga"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_GA,
        **_DIRECT_SEED,
        **_DIRECT_FIXED,
        **_DIRECT_SPACE,
        **_DIRECT_DISCRETE,
    },
    ("optimizer", "optimize_acqf_pso"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_SEED,
        **_DIRECT_FIXED,
        **_DIRECT_SPACE,
        "integer_dims": _INT_LIST,
        "swarm_size": _INT,
        "iterations": _INT,
        "inertia": _NUMBER,
        "cognitive": _NUMBER,
        "social": _NUMBER,
        "constraint_penalty": _NUMBER,
        "equality_tolerance": _NUMBER,
    },
    ("optimizer", "optimize_acqf_hybrid"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_SEED,
        **_DIRECT_FIXED,
        **_DIRECT_SPACE,
        "global_optimizer": _STRING,
        "global_options": _Parameter("option_map", nullable=True),
        "local_options": _Parameter("option_map", nullable=True),
        "num_restarts": _INT,
        "mixed_fixed_features_list": _Parameter("feature_map_array", nullable=True),
    },
    ("optimizer", "optimize_acqf_sampling"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_SEED,
        **_DIRECT_FIXED,
        **_DIRECT_SPACE,
        "num_samples": _INT,
        "batch_limit": _Parameter("integer", nullable=True),
        "method": _STRING,
    },
    ("optimizer", "optimize_acqf_torch"): {
        **_DIRECT_OPTIMIZER,
        **_DIRECT_RESTARTS,
        **_DIRECT_FIXED,
        "optimizer": _STRING,
        "timeout_sec": _Parameter("number", nullable=True),
        "constraint_mode": _STRING,
    },
    ("optimizer", "optimize_mixed_one_shot_acqf"): {
        "acq_function": _component("acquisition"),
        "bounds": _OPTIONAL_TENSOR,
        "categorical_features": _Parameter("categorical_map"),
        "q": _INT,
        "num_restarts": _INT,
        "raw_samples": _INT,
        "max_assignments": _INT,
        "constraints": _component("constraint"),
        "batch_initial_conditions": _OPTIONAL_TENSOR,
        "options": _Parameter("option_map", nullable=True),
        **_DIRECT_FIXED,
    },
    ("optimizer", "optimize_temporal_alternating"): {
        **_TEMPORAL_CLOCK,
        "acquisition": _component("acquisition", required=True),
        "initial_points": _TENSOR,
        "space": _component("variable_space", required=True),
        "max_steps": _INT,
        "num_samples": _INT,
        "seed": _INT,
    },
    ("optimizer", "optimize_temporal_discrete"): {
        **_TEMPORAL_CLOCK,
        **_TEMPORAL_HISTORY,
        **_DIRECT_SPACE,
        "acquisition": _component("acquisition", required=True),
        "designs": _TENSOR,
        "bounds": _TENSOR,
        "q": _INT,
        "max_batches": _INT,
        "chunk_size": _INT,
    },
    ("optimizer", "optimize_temporal_hamming"): {
        **_TEMPORAL_CLOCK,
        **_TEMPORAL_HISTORY,
        "acquisition": _component("acquisition", required=True),
        "initial_points": _TENSOR,
        "space": _component("variable_space", required=True),
        "max_steps": _INT,
        "trust_region_center": _OPTIONAL_TENSOR,
        "trust_region_radius": _Parameter("integer", nullable=True),
    },
    ("optimizer", "optimize_temporal_safe_acqf"): {
        **_TEMPORAL_CLOCK,
        **_DIRECT_SPACE,
        "acquisition": _component("acquisition", required=True),
        "safety_model": _component("model", required=True),
        "bounds": _TENSOR,
        "safety_constraints": _Parameter(
            "component_array", True, "outcome_constraint", "outcome_constraint"
        ),
        "forecast_scenarios": _OPTIONAL_TENSOR,
        "q": _INT,
        "beta": _NUMBER,
        "num_samples": _INT,
        **_DIRECT_SEED,
    },
    ("optimizer", "optimize_temporal_decoupled"): {
        "acquisition": _component("acquisition", required=True),
        "bounds": _TENSOR,
        "evaluation_masks": _Parameter("boolean_tensor", True, "tensor"),
        "decision_time": _Parameter("number", True),
        "evaluation_time": _Parameter("number", True),
        "time_dim": _INT,
        "fidelity_dim": _Parameter("integer", nullable=True),
        "fidelity_levels": _OPTIONAL_TENSOR,
        "output_costs": _TENSOR,
        "budget": _component("budget", required=True),
        "q": _INT,
        **_DIRECT_FIXED,
    },
    **{
        ("optimizer", name): {
            "acquisition": _component("acquisition", required=True),
            "bounds": _TENSOR,
            "masks": _Parameter("boolean_tensor", True, "tensor"),
            "decision_time": _Parameter("number", True),
            "evaluation_time": _Parameter("number", True),
            "fidelity_dim": _REQUIRED_INT,
            "fidelity_levels": _TENSOR,
            "output_costs": _OPTIONAL_TENSOR,
            "budget": _component("budget", required=True),
            "time_dim": _INT,
            "context_indices": _INT_LIST,
            "context": _OPTIONAL_TENSOR,
            "q": _INT,
            "num_samples": _INT,
            "max_assignments": _INT,
            **_DIRECT_SEED,
            "constraints": _component("constraint"),
            **_DIRECT_SPACE,
        }
        for name in ("optimize_temporal_mixed_fidelity", "optimize_temporal_output_fidelity")
    },
    ("dynamic_region_state", "DynamicMultiRegionState"): {
        "regions": _Parameter("component_array", True, "state", "state"),
        "restart_lengths": _Parameter("number_array", True),
        "clock": _Parameter("number", nullable=True),
    },
    ("model_proposal", "propose_dynamic_multi_region"): {
        **_ACQ_MODEL,
        **_TEMPORAL_CLOCK,
        **_DIRECT_SPACE,
        "state": _component("dynamic_region_state", required=True),
        "bounds": _TENSOR,
        "forecast_scenarios": _OPTIONAL_TENSOR,
        "forecast_weights": _OPTIONAL_TENSOR,
        "previous_centers": _OPTIONAL_TENSOR,
        "previous_generations": _INT_LIST,
        "excluded_X": _OPTIONAL_TENSOR,
        "num_candidates": _INT,
        "seed": _INT,
        "maximize": _BOOL,
        "acquisition_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "SingleTaskGP"): {**_EXACT, "covar_module": _component("kernel")},
    ("model", "MixedSingleTaskGP"): {
        **_EXACT,
        "cat_dims": _REQUIRED_INT_LIST,
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "MultiTaskGP"): {
        **_EXACT,
        "covar_module": _component("kernel"),
        "task_feature": _REQUIRED_INT,
        "rank": _INT,
        "output_tasks": _INT_LIST,
        "all_tasks": _INT_LIST,
        "task_covar_prior": _component("prior"),
        "validate_task_values": _BOOL,
    },
    ("model", "SingleTaskMultiFidelityGP"): {
        **_EXACT,
        "covar_module": _component("kernel"),
        "iteration_fidelity": _INT,
        "data_fidelities": _INT_LIST,
        "linear_truncated": _BOOL,
        "nu": _NUMBER,
    },
    ("model", "MixedMultiTaskGP"): {
        **_EXACT,
        "task_feature": _REQUIRED_INT,
        "cat_dims": _REQUIRED_INT_LIST,
        "rank": _INT,
        "output_tasks": _INT_LIST,
        "all_tasks": _INT_LIST,
        "task_covar_prior": _component("prior"),
        "validate_task_values": _BOOL,
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "MixedSingleTaskMultiFidelityGP"): {
        **_EXACT,
        "cat_dims": _REQUIRED_INT_LIST,
        "iteration_fidelity": _INT,
        "data_fidelities": _INT_LIST,
        "linear_truncated": _BOOL,
        "nu": _NUMBER,
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "MapSaasMultiFidelityGP"): {
        **_DATA,
        **_TRANSFORMS,
        "train_Yvar": _OPTIONAL_TENSOR,
        "likelihood": _component("likelihood"),
        "iteration_fidelity": _INT,
        "data_fidelities": _INT_LIST,
        "linear_truncated": _BOOL,
        "nu": _NUMBER,
    },
    ("model", "AdditiveMapSaasMultiFidelityGP"): {
        **_DATA,
        **_TRANSFORMS,
        "train_Yvar": _OPTIONAL_TENSOR,
        "likelihood": _component("likelihood"),
        "iteration_fidelity": _INT,
        "data_fidelities": _INT_LIST,
        "linear_truncated": _BOOL,
        "num_taus": _INT,
    },
    **{
        ("model", name): {
            **_DATA,
            "n_estimators": _INT,
            "random_state": _Parameter("integer", nullable=True),
            "cat_dims": _INT_LIST,
        }
        for name in ("RandomForestSurrogate", "ExtraTreesSurrogate")
    },
    **{
        ("model", name): {
            **_DATA,
            "n_members": _INT,
            "random_state": _Parameter("integer", nullable=True),
        }
        for name in ("GradientBoostingSurrogate", "HistGradientBoostingSurrogate")
    },
    **{
        ("model", name): {
            **_EXACT,
            "covar_module": _component("kernel"),
            "n_components": _REQUIRED_INT,
            **extra,
        }
        for name, extra in (
            ("PCAGP", {"center": _BOOL}),
            ("PLSGP", {"center": _BOOL, "eps": _NUMBER}),
            ("RandomProjectionGP", {"random_state": _INT}),
            ("OutputPCAGP", {"center": _BOOL}),
            ("OutputPLSGP", {"center": _BOOL, "eps": _NUMBER}),
        )
    },
    **{
        ("model", name): {
            **_DATA,
            **_TRANSFORMS,
            "train_Yvar": _OPTIONAL_TENSOR,
            "num_taus": _INT,
            **extra,
        }
        for name, extra in (
            ("AdditiveMapSaasSingleTaskGP", {}),
            ("EnsembleMapSaasSingleTaskGP", {"taus": _OPTIONAL_TENSOR}),
            (
                "MixedAdditiveMapSaasSingleTaskGP",
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "categorical_values": _Parameter("categorical_map"),
                },
            ),
            (
                "MixedEnsembleMapSaasSingleTaskGP",
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "categorical_values": _Parameter("categorical_map"),
                    "taus": _OPTIONAL_TENSOR,
                },
            ),
        )
    },
    ("model", "PairwiseGP"): {
        "datapoints": _TENSOR,
        "comparisons": _LABELS,
        "covar_module": _component("kernel"),
        "input_transform": _component("input_transform"),
        "jitter": _NUMBER,
        "xtol": _Parameter("number", nullable=True),
        "consolidate_rtol": _NUMBER,
        "consolidate_atol": _NUMBER,
        "maxfev": _Parameter("integer", nullable=True),
    },
    ("acquisition", "AnalyticExpectedUtilityOfBestOption"): {
        "pref_model": _component("model", required=True),
    },
    ("posterior_transform", "ScalarizedPosteriorTransform"): {
        "weights": _TENSOR,
        "offset": _NUMBER,
    },
    **{
        ("model", name): {
            **_DATA,
            "train_Yvar": _OPTIONAL_TENSOR,
            "lengthscale_floor": _NUMBER,
            "initial_lengthscale": _Parameter("number", nullable=True),
            **extra,
        }
        for name, extra in (
            ("NonstationarySingleTaskGP", {}),
            ("MixedNonstationarySingleTaskGP", {"cat_dims": _REQUIRED_INT_LIST}),
            ("NonstationaryKroneckerMultiTaskGP", {}),
            ("NonstationaryMultiTaskGP", {"task_feature": _REQUIRED_INT}),
            (
                "MixedNonstationaryMultiTaskGP",
                {"task_feature": _REQUIRED_INT, "cat_dims": _REQUIRED_INT_LIST},
            ),
        )
    },
    **{
        ("model", name): {
            **_DATA,
            "num_inducing": _INT,
            "df": _NUMBER,
            **extra,
        }
        for name, extra in (
            ("StudentTSingleTaskGP", {"covar_module": _component("kernel")}),
            (
                "MixedStudentTSingleTaskGP",
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "cont_kernel_factory": _Parameter(
                        "reference", runtime_type="callable", nullable=True
                    ),
                },
            ),
            (
                "StudentTMultiTaskGP",
                {
                    "task_feature": _REQUIRED_INT,
                    "covar_module": _component("kernel"),
                    "learn_inducing_points": _BOOL,
                },
            ),
            (
                "MixedStudentTMultiTaskGP",
                {
                    "task_feature": _REQUIRED_INT,
                    "cat_dims": _REQUIRED_INT_LIST,
                    "covar_module": _component("kernel"),
                    "learn_inducing_points": _BOOL,
                },
            ),
        )
    },
    **{
        ("model", name): {
            **_DATA,
            "hidden_dims": _INT_LIST,
            "num_inducing": _INT,
            "standardize_inputs": _BOOL,
            "eps": _NUMBER,
            "random_state": _INT,
            "posterior_samples": _INT,
            **extra,
        }
        for name, extra in (
            ("SingleTaskDeepGP", {}),
            (
                "MultiTaskDeepGP",
                {"task_feature": _REQUIRED_INT, "task_embedding_dim": _INT},
            ),
            (
                "MixedSingleTaskDeepGP",
                {"cat_dims": _REQUIRED_INT_LIST, "categorical_embedding_dim": _INT},
            ),
            (
                "MixedMultiTaskDeepGP",
                {
                    "task_feature": _REQUIRED_INT,
                    "cat_dims": _REQUIRED_INT_LIST,
                    "task_embedding_dim": _INT,
                    "categorical_embedding_dim": _INT,
                },
            ),
        )
    },
    **{
        ("model", name): {
            **_EXACT,
            "convex_parameterization": _BOOL,
            "prior_mean_of_support": _Parameter("number", nullable=True),
            "cache_model_trace": _BOOL,
            **(
                {
                    "task_feature": _REQUIRED_INT,
                    "task_covar_prior": _component("prior"),
                    "output_tasks": _Parameter("integer_array", nullable=True),
                    "all_tasks": _Parameter("integer_array", nullable=True),
                    "rank": _Parameter("integer", nullable=True),
                    "validate_task_values": _BOOL,
                }
                if "MultiTask" in name
                else {}
            ),
            **(
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "cont_kernel_factory": _Parameter(
                        "reference", runtime_type="callable", nullable=True
                    ),
                }
                if name.startswith("Mixed")
                else {"covar_module": _component("kernel")}
            ),
        }
        for name in (
            "RobustRelevancePursuitMultiTaskGP",
            "MixedRobustRelevancePursuitMultiTaskGP",
            "MixedRobustRelevancePursuitSingleTaskGP",
        )
    },
    **{
        ("model", name): {
            **_DATA,
            "noise_floor": _NUMBER,
            **_TRANSFORMS,
            **(
                {
                    "task_feature": _REQUIRED_INT,
                    "task_covar_prior": _component("prior"),
                    "output_tasks": _Parameter("integer_array", nullable=True),
                    "all_tasks": _Parameter("integer_array", nullable=True),
                    "rank": _Parameter("integer", nullable=True),
                    "validate_task_values": _BOOL,
                }
                if "MultiTask" in name
                else {}
            ),
            **(
                {
                    "iteration_fidelity": _Parameter("integer", nullable=True),
                    "data_fidelities": _Parameter("integer_array", nullable=True),
                }
                if "MultiFidelity" in name
                else {}
            ),
            **(
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "cont_kernel_factory": _Parameter(
                        "reference", runtime_type="callable", nullable=True
                    ),
                }
                if name.startswith("Mixed")
                else {}
            ),
        }
        for name in (
            "HeteroskedasticMultiFidelityGP",
            "HeteroskedasticMultiTaskGP",
            "MixedHeteroskedasticMultiTaskGP",
            "MixedHeteroskedasticSingleTaskGP",
        )
    },
    **{
        ("model", name): {
            **_DATA,
            "contamination_probability": _NUMBER,
            "inlier_scale": _NUMBER,
            "outlier_scale": _NUMBER,
            "num_inducing": _INT,
            "num_likelihood_samples": _INT,
            "beta": _NUMBER,
            **(
                {"task_feature": _REQUIRED_INT, "learn_inducing_points": _BOOL}
                if "MultiTask" in name
                else {}
            ),
            **({"cat_dims": _REQUIRED_INT_LIST} if name.startswith("Mixed") else {}),
            **(
                {
                    "cont_kernel_factory": _Parameter(
                        "reference", runtime_type="callable", nullable=True
                    )
                }
                if name == "MixedContaminatedSingleTaskGP"
                else {"covar_module": _component("kernel")}
            ),
        }
        for name in (
            "ContaminatedSingleTaskGP",
            "MixedContaminatedSingleTaskGP",
            "ContaminatedMultiTaskGP",
            "MixedContaminatedMultiTaskGP",
        )
    },
    **{
        ("model", name): {
            **_DATA,
            "num_inducing": _INT,
            "noise_floor": _NUMBER,
            "num_mc_samples": _INT,
            "beta_response": _NUMBER,
            "beta_noise": _NUMBER,
            **(
                {
                    "cat_dims": _REQUIRED_INT_LIST,
                    "cont_kernel_factory": _Parameter(
                        "reference", runtime_type="callable", nullable=True
                    ),
                    "noise_cont_kernel_factory": _Parameter(
                        "reference", runtime_type="callable", nullable=True
                    ),
                }
                if name.startswith("Mixed")
                else {
                    "covar_module": _component("kernel"),
                    "noise_covar_module": _component("kernel"),
                }
            ),
        }
        for name in (
            "JointHeteroskedasticSingleTaskGP",
            "MixedJointHeteroskedasticSingleTaskGP",
        )
    },
    **{
        ("model", name): {
            **_DATA,
            "train_Yvar": _TENSOR,
            "raw_replicate_X": _TENSOR,
            "raw_replicate_Y": _TENSOR,
            "replicate_counts": _LABELS,
            "replicate_variance": _TENSOR,
            **({"cat_dims": _REQUIRED_INT_LIST} if name.startswith("Mixed") else {}),
            **(
                {
                    "iteration_fidelity": _Parameter("integer", nullable=True),
                    "data_fidelities": _Parameter("integer_array", nullable=True),
                }
                if "MultiFidelity" in name
                else {}
            ),
        }
        for name in (
            "ReplicateNoiseSingleTaskGP",
            "MixedReplicateNoiseSingleTaskGP",
            "ReplicateNoiseMultiFidelityGP",
        )
    },
    ("model", "RobustRelevancePursuitSingleTaskGP"): {
        **_EXACT,
        "covar_module": _component("kernel"),
        "convex_parameterization": _BOOL,
        "prior_mean_of_support": _Parameter("number", nullable=True),
        "cache_model_trace": _BOOL,
    },
    ("model", "HeteroskedasticSingleTaskGP"): {
        **_DATA,
        **_TRANSFORMS,
        "noise_floor": _NUMBER,
    },
    ("model", "UncertainInputSingleTaskGP"): {
        **_DATA,
        "train_X_std": _OPTIONAL_TENSOR,
        "train_X_covar": _OPTIONAL_TENSOR,
    },
    ("model", "MixedUncertainInputSingleTaskGP"): {
        **_DATA,
        "cat_dims": _REQUIRED_INT_LIST,
        "train_X_std": _OPTIONAL_TENSOR,
        "train_X_covar": _OPTIONAL_TENSOR,
    },
    ("model", "UncertainCategoricalSingleTaskGP"): {
        "train_X_cont": _TENSOR,
        "train_category_probabilities": _TENSOR,
        "train_Y": _TENSOR,
        "train_Yvar": _OPTIONAL_TENSOR,
    },
    **{
        ("model", name): {
            **_DATA,
            "latent_dim": _REQUIRED_INT,
            "hidden_dims": _INT_LIST,
            "activation": _STRING,
            "standardize": _BOOL,
            "eps": _NUMBER,
            "random_state": _INT,
            "train_Yvar": _OPTIONAL_TENSOR,
            "likelihood": _component("likelihood"),
            "outcome_transform": _component("outcome_transform"),
            **extra,
        }
        for name, extra in (
            ("JointEncoderGP", {}),
            ("HybridAutoEncoderGP", {"reconstruction_weight": _NUMBER}),
            ("MixedJointEncoderGP", {"cat_dims": _REQUIRED_INT_LIST}),
            (
                "MixedHybridAutoEncoderGP",
                {"cat_dims": _REQUIRED_INT_LIST, "reconstruction_weight": _NUMBER},
            ),
        )
    },
    ("model", "SpectralMixtureGP"): {
        **_DATA,
        **_TRANSFORMS,
        "train_Yvar": _OPTIONAL_TENSOR,
        "num_mixtures": _INT,
        "initialization": _STRING,
        "likelihood": _component("likelihood"),
    },
    ("model", "CensoredSingleTaskGP"): {
        "train_X": _TENSOR,
        "lower": _TENSOR,
        "upper": _TENSOR,
        "noise_scale": _Parameter("number", True),
        "covar_module": _component("kernel"),
        "num_inducing": _INT,
        "cat_dims": _Parameter("integer_array", nullable=True),
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "ColoredNoiseStateSpaceGP"): {
        **_DATA,
        "train_Yvar": _OPTIONAL_TENSOR,
        "nu": _NUMBER,
        "lengthscale": _Parameter("number", nullable=True),
        "outputscale": _Parameter("number", nullable=True),
        "noise_variance": _Parameter("number", nullable=True),
        "mean": _Parameter("number", nullable=True),
        "error_lengthscale": _Parameter("number", True),
        "error_variance": _Parameter("number", True),
        "error_nu": _NUMBER,
        "learn_error": _BOOL,
    },
    **{
        ("model", name): {
            **_DATA,
            "train_Yvar": _OPTIONAL_TENSOR,
            "nus": _Parameter("number_array"),
            "lengthscales": _OPTIONAL_TENSOR,
            "mixing": _OPTIONAL_TENSOR,
            "learn_mixing": _BOOL,
            "shared_lengthscale": _BOOL,
            "noise_factor": _OPTIONAL_TENSOR,
            "learn_noise_factor": _BOOL,
            **(
                {
                    "error_lengthscales": _TENSOR,
                    "error_mixing": _TENSOR,
                    "error_nus": _Parameter("number_array", True),
                    "learn_error": _BOOL,
                }
                if name == "MultiOutputColoredNoiseStateSpaceGP"
                else {}
            ),
        }
        for name in ("MultiOutputStateSpaceMaternGP", "MultiOutputColoredNoiseStateSpaceGP")
    },
    ("model", "TemporalBinaryGraphGP"): {
        **_DATA,
        "time_dim": _INT,
        "train_Yvar": _OPTIONAL_TENSOR,
        "time_lengthscale": _NUMBER,
    },
    ("model", "GPStateSpaceModel"): {
        "transition_model": _component("model", required=True),
        "observation_matrix": _TENSOR,
        "observation_variance": _TENSOR,
        "process_variance": _TENSOR,
    },
    ("model", "LongFormatMultiOutputGP"): {
        **_ACQ_MODEL,
        "task_ids": _TENSOR,
    },
    ("model", "ScenarioMomentGP"): {
        **_ACQ_MODEL,
        "offsets": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "covariance_layout": _Parameter("string", nullable=True),
    },
    ("model", "StreamingVariationalGP"): {
        "model": _Parameter("reference", True, "streaming_base_model"),
    },
    ("model", "StateSpaceMaternGP"): {
        **_DATA,
        "train_Yvar": _OPTIONAL_TENSOR,
        "nu": _NUMBER,
        "lengthscale": _Parameter("number", nullable=True),
        "outputscale": _Parameter("number", nullable=True),
        "noise_variance": _Parameter("number", nullable=True),
        "mean": _Parameter("number", nullable=True),
    },
    ("model", "DynamicGP"): {
        **_DATA,
        "decision_time": _Parameter("number", True),
        "time_dim": _INT,
        "available_times": _OPTIONAL_TENSOR,
        "train_Yvar": _OPTIONAL_TENSOR,
        "time_lengthscale": _NUMBER,
        "max_count": _Parameter("integer", nullable=True),
        "max_age": _Parameter("number", nullable=True),
        "restart_time": _Parameter("number", nullable=True),
        "half_life": _Parameter("number", nullable=True),
        "cat_dims": _INT_LIST,
        "mean_module": _component("mean"),
        "outcome_transform": _component("outcome_transform"),
        "covar_module": _component("kernel"),
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "DynamicModelList"): {
        **_DATA,
        "decision_time": _Parameter("number", True),
        "time_dim": _INT,
        "available_times": _OPTIONAL_TENSOR,
        "train_Yvar": _OPTIONAL_TENSOR,
        "time_lengthscale": _NUMBER,
        "max_count": _Parameter("integer", nullable=True),
        "max_age": _Parameter("number", nullable=True),
        "restart_time": _Parameter("number", nullable=True),
        "half_life": _Parameter("number", nullable=True),
        "cat_dims": _INT_LIST,
        "mean_module": _component("mean"),
        "outcome_transform": _component("outcome_transform"),
        "covar_module": _component("kernel"),
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "MultioutputStreamingFromFittedGPs"): {
        "model": _Parameter("reference", True, "model_list"),
    },
    ("model", "TemporalHeterogeneousModel"): {
        "history": _Parameter("reference", True, "temporal_history"),
        "decision_time": _Parameter("number", True),
        "families": _Parameter("temporal_family_array", True),
        "num_classes": _Parameter("nullable_integer_array", True),
        "fidelity_dims": _INT_LIST,
        "time_lengthscale": _NUMBER,
        "max_count": _Parameter("integer", nullable=True),
        "max_age": _Parameter("number", nullable=True),
        "max_inducing": _INT,
    },
    ("model", "TemporalDecoupledModel"): {
        "history": _Parameter("reference", True, "temporal_history"),
        "decision_time": _Parameter("number", True),
        "fidelity_dims": _INT_LIST,
        "cat_dims": _INT_LIST,
        "time_lengthscale": _NUMBER,
        "max_count": _Parameter("integer", nullable=True),
        "max_age": _Parameter("number", nullable=True),
    },
    ("model", "TemporalBinaryGraphFromHistory"): {
        **_DATA,
        "decision_time": _Parameter("number", True),
        "available_times": _OPTIONAL_TENSOR,
        "time_dim": _INT,
        "train_Yvar": _OPTIONAL_TENSOR,
        "time_lengthscale": _NUMBER,
        "max_count": _Parameter("integer", nullable=True),
        "max_age": _Parameter("number", nullable=True),
        "restart_time": _Parameter("number", nullable=True),
    },
    ("model", "TemporalSVGP"): {
        **_DATA,
        "num_inducing": _REQUIRED_INT,
        "time_dim": _INT,
        "covar_module": _component("kernel"),
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
        "learn_inducing_points": _Parameter("boolean", nullable=True),
        "cat_dims": _Parameter("integer_array", nullable=True),
    },
    ("model", "TemporalMultioutputSVGP"): {
        **_DATA,
        "num_inducing": _REQUIRED_INT,
        "time_dim": _INT,
        "cat_dims": _Parameter("integer_array", nullable=True),
        "learn_inducing_points": _Parameter("boolean", nullable=True),
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "TemporalLocalGP"): {
        **_DATA,
        "center": _Parameter("number", True),
        "size": _REQUIRED_INT,
        "time_dim": _INT,
        "cutoff": _Parameter("number", nullable=True),
        "train_Yvar": _OPTIONAL_TENSOR,
        "covar_module": _component("kernel"),
        "cat_dims": _Parameter("integer_array", nullable=True),
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "TemporalWeightedGP"): {
        **_DATA,
        "train_Yvar": _TENSOR,
        "as_of": _Parameter("number", True),
        "half_life": _Parameter("number", True),
        "time_dim": _INT,
        "max_count": _Parameter("integer", nullable=True),
        "max_age": _Parameter("number", nullable=True),
        "min_weight": _NUMBER,
        "covar_module": _component("kernel"),
        "cat_dims": _Parameter("integer_array", nullable=True),
        "mean_module": _component("mean"),
        "cont_kernel_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "TemporalSKI"): {
        **_DATA,
        "grid_size": _REQUIRED_INT,
        "grid_bounds": _Parameter("number_array", True),
        "time_dim": _INT,
        "base_kernel": _component("kernel"),
    },
    **{
        ("model", f"{family}{task}Classifier"): {
            **_DATA,
            "train_Y": _LABELS,
            "random_state": _Parameter("integer", nullable=True),
            **({"num_classes": _REQUIRED_INT} if task != "Binary" else {}),
            **({"n_estimators": _INT} if family != "HistGradientBoosting" else {}),
            **({"max_iter": _INT} if family == "HistGradientBoosting" else {}),
        }
        for family in (
            "RandomForest",
            "ExtraTrees",
            "GradientBoosting",
            "HistGradientBoosting",
        )
        for task in ("Binary", "Multiclass", "Ordinal")
    },
    **{
        ("model", f"{task}SingleTaskDeepGPClassifier"): {
            **_DATA,
            "train_Y": _LABELS,
            "hidden_dims": _INT_LIST,
            "num_inducing": _INT,
            "standardize_inputs": _BOOL,
            "random_state": _INT,
            "posterior_samples": _INT,
            **({"num_classes": _REQUIRED_INT} if task != "Binary" else {}),
        }
        for task in ("Binary", "Multiclass", "Ordinal")
    },
    ("model", "RGPEModel"): {
        "source_models": _Parameter("component_array", True, "model", "model"),
        "target_model": _component("model", required=True),
        "weights": _TENSOR,
    },
    ("analysis", "rgpe_weights"): {
        "source_models": _Parameter("component_array", True, "model", "model"),
        "target_x": _TENSOR,
        "target_y": _TENSOR,
        "target_loo_predictions": _TENSOR,
        "n_bootstrap": _INT,
        "seed": _INT,
    },
    ("analysis", "select_warm_start_points"): {
        "bounds": _TENSOR,
        "n": _REQUIRED_INT,
        "source_x": _OPTIONAL_TENSOR,
        "source_y": _OPTIONAL_TENSOR,
        "source_model": _component("model"),
        "maximize": _BOOL,
        "seed": _Parameter("integer", nullable=True),
    },
    ("discrete_state", "DiscreteTrustRegionState"): {
        "radius": _INT,
        "min_radius": _INT,
        "max_radius": _INT,
        "success_tolerance": _INT,
        "failure_tolerance": _INT,
        "successes": _INT,
        "failures": _INT,
        "restart_triggered": _BOOL,
    },
    ("search_strategy", "HammingLocalSearchStrategy"): {
        "space": _component("variable_space", required=True),
        "initial_points": _TENSOR,
        "constraints": _component("constraint"),
        "max_steps": _INT,
        "trust_region_center": _OPTIONAL_TENSOR,
        "trust_region_radius": _Parameter("integer", nullable=True),
    },
    ("search_strategy", "DiscreteTrustRegionStrategy"): {
        "space": _component("variable_space", required=True),
        "center": _TENSOR,
        "state": _component("discrete_state", required=True),
        "initial_points": _OPTIONAL_TENSOR,
        "constraints": _component("constraint"),
        "max_steps": _INT,
    },
    ("model", "SingleTaskVariationalGP"): {
        **_VARIATIONAL,
        "likelihood": _component("likelihood"),
        "num_outputs": _INT,
        "covar_module": _component("kernel"),
        "mean_module": _component("mean"),
        **_TRANSFORMS,
    },
    ("model", "BinarySingleTaskGPClassifier"): {
        **_VARIATIONAL,
        "train_Y": _LABELS,
        "covar_module": _component("kernel"),
        "mean_module": _component("mean"),
        "input_transform": _component("input_transform"),
    },
    ("model", "MulticlassSingleTaskGPClassifier"): _CLASSIFIER,
    ("model", "OrdinalSingleTaskGPClassifier"): _CLASSIFIER,
    ("kernel", "RBFKernel"): _KERNEL,
    ("kernel", "MaternKernel"): {**_KERNEL, "nu": _NUMBER},
    ("kernel", "PeriodicKernel"): {**_KERNEL, "period_length_prior": _component("prior")},
    ("kernel", "ScaleKernel"): {
        "base_kernel": _component("kernel", required=True),
        "outputscale_prior": _component("prior"),
    },
    ("kernel", "AdditiveKernel"): {
        "kernels": _Parameter("component_array", True, "kernel", "kernel"),
    },
    ("kernel", "ProductKernel"): {
        "kernels": _Parameter("component_array", True, "kernel", "kernel"),
    },
    ("mean", "ConstantMean"): {"constant_prior": _component("prior")},
    ("mean", "ZeroMean"): {},
    ("mean", "LinearMean"): {"input_size": _REQUIRED_INT, "bias": _BOOL},
    ("likelihood", "GaussianLikelihood"): {"noise_prior": _component("prior")},
    ("likelihood", "BernoulliLikelihood"): {},
    ("prior", "NormalPrior"): {
        "loc": _Parameter("number", True),
        "scale": _Parameter("number", True),
    },
    ("prior", "GammaPrior"): {
        "concentration": _Parameter("number", True),
        "rate": _Parameter("number", True),
    },
    ("prior", "LogNormalPrior"): {
        "loc": _Parameter("number", True),
        "scale": _Parameter("number", True),
    },
    ("input_transform", "Normalize"): {
        "d": _REQUIRED_INT,
        "bounds": _OPTIONAL_TENSOR,
        "indices": _INT_LIST,
    },
    ("outcome_transform", "Standardize"): {"m": _REQUIRED_INT, "min_stdv": _NUMBER},
    **{
        ("acquisition", name): {
            **_ANALYTIC,
            "best_f": _REQUIRED_NUMBER_OR_TENSOR,
        }
        for name in ("LogProbabilityOfImprovement", "qAnalyticProbabilityOfImprovement")
    },
    ("acquisition", "PosteriorStandardDeviation"): _ANALYTIC,
    ("acquisition", "qLowerConfidenceBound"): {
        **_MC,
        "beta": _Parameter("number", True),
    },
    ("acquisition", "qProbabilityOfImprovement"): {
        **_MC,
        "best_f": _REQUIRED_NUMBER_OR_TENSOR,
        "tau": _NUMBER,
        "constraints": _Parameter("callable_array", nullable=True),
        "eta": _Parameter("number_or_tensor"),
    },
    ("acquisition", "qPosteriorStandardDeviation"): {
        **_MC,
        "constraints": _Parameter("callable_array", nullable=True),
        "eta": _Parameter("number_or_tensor"),
    },
    **{
        ("acquisition", name): {
            **_ACQ_MODEL,
            "best_f": _REQUIRED_NUMBER_OR_TENSOR,
            "objective_index": _REQUIRED_INT,
            "constraints": _Parameter("outcome_bounds", True),
            "maximize": _BOOL,
        }
        for name in ("LogConstrainedExpectedImprovement", "ConstrainedExpectedImprovement")
    },
    ("acquisition", "LogProbabilityOfFeasibility"): {
        **_ACQ_MODEL,
        "constraints": _Parameter("outcome_bounds", True),
    },
    ("acquisition", "ExpectedHypervolumeImprovement"): {
        **_ACQ_MODEL,
        "ref_point": _Parameter("number_array", True),
        "partitioning": _component("partitioning", required=True),
        "posterior_transform": _component("posterior_transform"),
    },
    ("acquisition", "qExpectedHypervolumeImprovement"): {
        **_ACQ_MODEL,
        "ref_point": _Parameter("number_array", True),
        "partitioning": _component("partitioning", required=True),
        "sampler": _component("sampler"),
        "objective": _component("multi_output_objective"),
        "constraints": _Parameter("callable_array", nullable=True),
        "X_pending": _OPTIONAL_TENSOR,
        "eta": _Parameter("number_or_tensor"),
        "fat": _BOOL,
    },
    ("acquisition", "qNoisyExpectedHypervolumeImprovement"): {
        **_ACQ_MODEL,
        "ref_point": _Parameter("number_array", True),
        "X_baseline": _TENSOR,
        "sampler": _component("sampler"),
        "objective": _component("multi_output_objective"),
        "constraints": _Parameter("callable_array", nullable=True),
        "X_pending": _OPTIONAL_TENSOR,
        "eta": _Parameter("number_or_tensor"),
        "fat": _BOOL,
        "prune_baseline": _BOOL,
        "alpha": _NUMBER,
        "cache_pending": _BOOL,
        "max_iep": _INT,
        "incremental_nehvi": _BOOL,
        "cache_root": _Parameter("boolean", nullable=True),
        "marginalize_dim": _Parameter("integer", nullable=True),
    },
    ("acquisition", "qLogNParEGO"): {
        **_ACQ_MODEL,
        "X_baseline": _TENSOR,
        "scalarization_weights": _OPTIONAL_TENSOR,
        "sampler": _component("sampler"),
        "objective": _component("multi_output_objective"),
        "constraints": _Parameter("callable_array", nullable=True),
        "X_pending": _OPTIONAL_TENSOR,
        "eta": _Parameter("number_or_tensor"),
        "fat": _BOOL,
        "prune_baseline": _BOOL,
        "cache_root": _Parameter("boolean", nullable=True),
        "tau_relu": _NUMBER,
        "tau_max": _NUMBER,
        "incremental": _BOOL,
    },
    ("multi_output_objective", "IdentityMCMultiOutputObjective"): {
        "outcomes": _Parameter("integer_array", nullable=True),
        "num_outcomes": _Parameter("integer", nullable=True),
    },
    ("multi_output_objective", "WeightedMCMultiOutputObjective"): {
        "weights": _TENSOR,
        "outcomes": _Parameter("integer_array", nullable=True),
        "num_outcomes": _Parameter("integer", nullable=True),
    },
    ("multi_output_objective", "GenericMCMultiOutputObjective"): {"objective": _CALLABLE},
    **{
        ("acquisition", name): {
            **_ANALYTIC,
            "candidate_set": _TENSOR,
            "num_mv_samples": _INT,
            "use_gumbel": _BOOL,
            "X_pending": _OPTIONAL_TENSOR,
            "train_inputs": _OPTIONAL_TENSOR,
            **(
                {"num_fantasies": _INT, "num_y_samples": _INT} if name == "qMaxValueEntropy" else {}
            ),
        }
        for name in ("qMaxValueEntropy", "qLowerBoundMaxValueEntropy")
    },
    **{
        ("acquisition", name): {
            **_ANALYTIC,
            "candidate_set": _TENSOR,
            "num_fantasies": _INT,
            "num_mv_samples": _INT,
            "num_y_samples": _INT,
            "use_gumbel": _BOOL,
            "X_pending": _OPTIONAL_TENSOR,
            "cost_aware_utility": _component("cost_utility"),
            "project": _Parameter("reference", runtime_type="callable"),
            **(
                {"expand": _Parameter("reference", runtime_type="callable")}
                if name == "qMultiFidelityMaxValueEntropy"
                else {}
            ),
        }
        for name in (
            "qMultiFidelityMaxValueEntropy",
            "qMultiFidelityLowerBoundMaxValueEntropy",
        )
    },
    ("acquisition", "qJointEntropySearch"): {
        **_ACQ_MODEL,
        "optimal_inputs": _TENSOR,
        "optimal_outputs": _TENSOR,
        "condition_noiseless": _BOOL,
        "posterior_transform": _component("posterior_transform"),
        "X_pending": _OPTIONAL_TENSOR,
        "estimation_type": _STRING,
        "num_samples": _INT,
    },
    **{
        ("acquisition", name): {
            **_ACQ_MODEL,
            ("optimal_inputs" if name == "qPredictiveEntropySearch" else "pareto_sets"): _TENSOR,
            "maximize": _BOOL,
            "X_pending": _OPTIONAL_TENSOR,
            "max_ep_iterations": _INT,
            "ep_jitter": _NUMBER,
            "test_jitter": _NUMBER,
            "threshold": _NUMBER,
        }
        for name in ("qPredictiveEntropySearch", "qMultiObjectivePredictiveEntropySearch")
    },
    **{
        ("acquisition", name): {
            **_ACQ_MODEL,
            "hypercell_bounds": _TENSOR,
            "X_pending": _OPTIONAL_TENSOR,
            "estimation_type": _STRING,
            "num_samples": _INT,
            **(
                {"pareto_sets": _TENSOR, "pareto_fronts": _TENSOR}
                if name == "qLowerBoundMultiObjectiveJointEntropySearch"
                else {}
            ),
        }
        for name in (
            "qLowerBoundMultiObjectiveJointEntropySearch",
            "qLowerBoundMultiObjectiveMaxValueEntropySearch",
        )
    },
    ("acquisition", "qExpectedUtilityOfBestOption"): {
        "pref_model": _component("model", required=True),
        "outcome_model": _Parameter("reference", runtime_type="deterministic_model", nullable=True),
        "sampler": _component("sampler"),
        "objective": _component("objective"),
        "posterior_transform": _component("posterior_transform"),
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "PairwiseBayesianActiveLearningByDisagreement"): {
        "pref_model": _component("model", required=True),
        "outcome_model": _Parameter("reference", runtime_type="deterministic_model", nullable=True),
        "num_samples": _INT,
        "std_noise": _NUMBER,
    },
    ("acquisition", "qNegIntegratedPosteriorVariance"): {
        **_ACQ_MODEL,
        "mc_points": _TENSOR,
        "sampler": _component("sampler"),
        "posterior_transform": _component("posterior_transform"),
        "X_pending": _OPTIONAL_TENSOR,
    },
    **{
        ("acquisition", name): {
            **_ACQ_MODEL,
            "maximize": _BOOL,
            "X_observed": _TENSOR,
            "num_fantasies": _INT,
            **(
                {"posterior_transform": _component("posterior_transform")}
                if name == "LogNoisyExpectedImprovement"
                else {}
            ),
        }
        for name in ("NoisyExpectedImprovement", "LogNoisyExpectedImprovement")
    },
    ("acquisition", "qLogProbabilityOfFeasibility"): {
        **_MC,
        "constraints": _Parameter("callable_array", True),
        "eta": _Parameter("number_or_tensor"),
        "fat": _BOOL,
        "tau_max": _NUMBER,
    },
    **{
        ("acquisition", name): {
            "model": _Parameter("reference", True, "model_list"),
            "ref_point": _TENSOR,
            "num_fantasies": _INT,
            "num_pareto": _INT,
            "sampler": _component("sampler"),
            "inner_sampler": _component("sampler"),
            "objective": _component("multi_output_objective"),
            "X_evaluation_mask": _Parameter("boolean_tensor", runtime_type="tensor", nullable=True),
            "X_pending_evaluation_mask": _Parameter(
                "boolean_tensor", runtime_type="tensor", nullable=True
            ),
            "X_pending": _OPTIONAL_TENSOR,
            "current_value": _OPTIONAL_TENSOR,
            "use_posterior_mean": _BOOL,
            "cost_aware_utility": _component("cost_utility"),
            "log": _BOOL,
            **(
                {
                    "target_fidelities": _Parameter("feature_map", True),
                    "project": _Parameter("reference", runtime_type="callable"),
                    "valfunc_argfac": _Parameter(
                        "reference", runtime_type="callable", nullable=True
                    ),
                }
                if name == "qMultiFidelityHypervolumeKnowledgeGradient"
                else {}
            ),
        }
        for name in ("qHypervolumeKnowledgeGradient", "qMultiFidelityHypervolumeKnowledgeGradient")
    },
    ("acquisition", "LogExpectedImprovement"): {
        "model": _component("model", required=True),
        "best_f": _Parameter("number", True),
        "maximize": _BOOL,
        "posterior_transform": _component("posterior_transform"),
    },
    ("acquisition", "ExpectedImprovement"): {
        **_ANALYTIC,
        "best_f": _Parameter("number", True),
    },
    ("acquisition", "ProbabilityOfImprovement"): {
        **_ANALYTIC,
        "best_f": _Parameter("number", True),
    },
    ("acquisition", "UpperConfidenceBound"): {
        **_ANALYTIC,
        "beta": _Parameter("number", True),
    },
    ("acquisition", "ScalarizedPosteriorMean"): {
        **_ACQ_MODEL,
        "weights": _TENSOR,
        "posterior_transform": _component("posterior_transform"),
    },
    ("acquisition", "ProjectedAcquisitionFunction"): {
        "base_value_function": _component("acquisition", required=True),
        "project": _Parameter("reference", True, "callable"),
    },
    ("acquisition", "PairwiseMCPosteriorVariance"): {
        **_ACQ_MODEL,
        "objective": _component("objective", required=True),
        "sampler": _component("sampler"),
    },
    ("acquisition", "PosteriorMean"): _ANALYTIC,
    ("acquisition", "qLogExpectedImprovement"): {
        **_MC,
        "constraints": _Parameter("callable_array", nullable=True),
        "best_f": _Parameter("number", True),
    },
    ("acquisition", "qLogNoisyExpectedImprovement"): {
        **_MC,
        "constraints": _Parameter("callable_array", nullable=True),
        "X_baseline": _TENSOR,
        "prune_baseline": _BOOL,
    },
    ("acquisition", "qUpperConfidenceBound"): {
        **_MC,
        "beta": _Parameter("number", True),
    },
    ("acquisition", "qExpectedImprovement"): {
        **_MC,
        "constraints": _Parameter("callable_array", nullable=True),
        "best_f": _Parameter("number", True),
    },
    ("acquisition", "qNoisyExpectedImprovement"): {
        **_MC,
        "constraints": _Parameter("callable_array", nullable=True),
        "X_baseline": _TENSOR,
        "prune_baseline": _BOOL,
    },
    ("acquisition", "qSimpleRegret"): _MC,
    ("acquisition", "qMultiFidelityKnowledgeGradient"): {
        **_ACQ_MODEL,
        "num_fantasies": _INT,
        "sampler": _component("sampler"),
        "X_pending": _OPTIONAL_TENSOR,
        "current_value": _OPTIONAL_TENSOR,
        "cost_aware_utility": _component("cost_utility"),
        "project": _Parameter("reference", runtime_type="callable", nullable=True),
        "expand": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("cost_model", "AffineFidelityCostModel"): {
        "fidelity_weights": _Parameter("feature_map", True),
        "fixed_cost": _NUMBER,
    },
    ("cost_utility", "InverseCostWeightedUtility"): {
        "cost_model": _component("cost_model", required=True),
        "use_mean": _BOOL,
    },
    ("acquisition", "qMultiStepLookahead"): {
        **_ACQ_MODEL,
        "batch_sizes": _REQUIRED_INT_LIST,
        "num_fantasies": _INT_LIST,
        "samplers": _Parameter("component_array", component_kind="sampler"),
        "X_pending": _OPTIONAL_TENSOR,
        "objective": _component("objective"),
        "posterior_transform": _component("posterior_transform"),
    },
    **{
        ("acquisition", name): {**_ACQ_MODEL, "beta": _NUMBER}
        for name in ("LatentStraddle", "qLatentStraddle")
    },
    ("acquisition", "qStraddle"): {
        **_ACQ_MODEL,
        "target": _REQUIRED_NUMBER_OR_TENSOR,
        "beta": _NUMBER,
        "output_index": _Parameter("integer", nullable=True),
    },
    ("acquisition", "qBoundaryVariance"): {
        **_ACQ_MODEL,
        "target": _REQUIRED_NUMBER_OR_TENSOR,
        "output_index": _Parameter("integer", nullable=True),
    },
    ("acquisition", "qRandomizedStraddle"): {
        **_ACQ_MODEL,
        "target": _REQUIRED_NUMBER_OR_TENSOR,
        "output_index": _Parameter("integer", nullable=True),
    },
    ("acquisition", "qJointPosteriorEntropy"): {**_ACQ_MODEL, "jitter": _NUMBER},
    ("acquisition", "TemporalCostAwareAcquisition"): {
        "acquisition": _component("acquisition", required=True),
        "cost": _CALLABLE,
        "delay": _Parameter("reference", runtime_type="callable", nullable=True),
        "discount_rate": _NUMBER,
        "log_utility": _BOOL,
    },
    ("acquisition", "TemporalRobustAcquisition"): {
        "acquisition": _component("acquisition", required=True),
        "offsets": _TENSOR,
        "dimensions": _REQUIRED_INT_LIST,
        "time_dim": _INT,
        "risk": _Parameter("reference", runtime_type="callable", nullable=True),
        "log_worst_case": _BOOL,
    },
    ("acquisition", "TemporalBinaryRobustAcquisition"): {
        "acquisition": _component("acquisition", required=True),
        "flip_masks": _Parameter("boolean_tensor", True, "tensor"),
        "dimensions": _REQUIRED_INT_LIST,
        "time_dim": _INT,
        "risk": _Parameter("reference", runtime_type="callable", nullable=True),
        "log_worst_case": _BOOL,
    },
    ("acquisition", "TemporalIntegratedVarianceReduction"): {
        **_ACQ_MODEL,
        "observation_variance": _Parameter("number", True),
        "reference_X": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
    },
    ("acquisition", "TemporalInformationGain"): {
        **_ACQ_MODEL,
        "observation_variance": _Parameter("number", True),
        "reference_X": _TENSOR,
        "reference_jitter": _NUMBER,
    },
    ("acquisition", "TemporalUncertainty"): {
        **_ACQ_MODEL,
        "observation_variance": _Parameter("number", True),
    },
    ("acquisition", "TemporalLevelSetReduction"): {
        **_ACQ_MODEL,
        "observation_variance": _Parameter("number", True),
        "reference_X": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "threshold": _Parameter("number", True),
    },
    ("acquisition", "TemporalConditionalVarianceReduction"): {
        **_ACQ_MODEL,
        "observation_variance": _Parameter("number", True),
        "reference_X": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "TemporalConditionalInformationGain"): {
        **_ACQ_MODEL,
        "observation_variance": _Parameter("number", True),
        "reference_X": _TENSOR,
        "reference_jitter": _NUMBER,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "TemporalConditionalLevelSetReduction"): {
        **_ACQ_MODEL,
        "observation_variance": _Parameter("number", True),
        "reference_X": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "threshold": _Parameter("number", True),
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "TemporalCategoricalRobustAcquisition"): {
        "acquisition": _component("acquisition", required=True),
        "levels": _Parameter("tensor_map", True),
        "transitions": _Parameter("tensor_map", True),
        "time_dim": _INT,
        "risk": _Parameter("reference", runtime_type="callable", nullable=True),
        "log_worst_case": _BOOL,
    },
    **{
        ("acquisition", name): {
            parameter: _Parameter("reference", True, native_type),
            "history": _Parameter("reference", True, "temporal_history"),
            "decision_time": _Parameter("number", True),
            "deadline": _Parameter("number", True),
            "arrival": _CALLABLE,
            **(
                {"pending_sampler": _Parameter("reference", True, "list_sampler")}
                if name == "TemporalDecoupledKnowledgeGradient"
                else {}
            ),
        }
        for name, parameter, native_type in (
            ("TemporalDecoupledInformationGain", "information", "decoupled_epig"),
            ("TemporalDecoupledKnowledgeGradient", "knowledge_gradient", "decoupled_kg"),
            (
                "TemporalDecoupledParticleKnowledgeGradient",
                "knowledge_gradient",
                "decoupled_particle_kg",
            ),
        )
    },
    ("acquisition", "TemporalHeterogeneousInformationGain"): {
        "model": _Parameter("reference", True, "heterogeneous_model"),
        "history": _Parameter("reference", True, "temporal_history"),
        "reference_X": _TENSOR,
        "X_evaluation_mask": _Parameter("boolean_tensor", True, "tensor"),
        "output_weights": _TENSOR,
        "observation_variances": _Parameter("nullable_number_array", True),
        "decision_time": _Parameter("number", True),
        "deadline": _Parameter("number", True),
        "arrival": _CALLABLE,
        "num_samples": _INT,
    },
    ("acquisition", "ClassificationProbabilityAcquisition"): {
        "probability_of_feasibility": _Parameter("reference", True, "classification_pof"),
    },
    ("acquisition", "FeasibilityWeightedAcquisition"): {
        "objective_acquisition": _component("acquisition", required=True),
        "probability_of_feasibility": _Parameter("reference", True, "torch_module"),
        "q_reduction": _STRING,
    },
    ("acquisition", "qDecoupledKnowledgeGradient"): {
        "model": _Parameter("reference", True, "model_list_gp"),
        "decision_X": _TENSOR,
        "weights": _TENSOR,
        "sampler": _Parameter("reference", True, "list_sampler"),
        "X_evaluation_mask": _Parameter("boolean_tensor", True, "tensor"),
        "target_fidelities": _Parameter("feature_map", nullable=True),
        "constraint_indices": _INT_LIST,
        "constraint_thresholds": _OPTIONAL_TENSOR,
        "infeasible_utility": _Parameter("number", nullable=True),
    },
    ("acquisition", "qDecoupledExpectedPredictiveInformationGain"): {
        "model": _Parameter("reference", True, "model_list_gp"),
        "target_X": _TENSOR,
        "X_evaluation_mask": _Parameter("boolean_tensor", True, "tensor"),
        "observation_noise": _TENSOR,
        "output_weights": _OPTIONAL_TENSOR,
        "target_fidelities": _Parameter("feature_map", nullable=True),
        "candidate_noise_functions": _Parameter("nullable_callable_array", nullable=True),
        "target_noise_functions": _Parameter("nullable_callable_array", nullable=True),
    },
    ("acquisition", "qDecoupledActiveLearning"): {
        "model": _Parameter("reference", True, "heterogeneous_model"),
        "components": _Parameter("component_array", True, "acquisition", "acquisition"),
        "X_evaluation_mask": _Parameter("boolean_tensor", True, "tensor"),
        "output_weights": _TENSOR,
    },
    ("acquisition", "qDecoupledParticleKnowledgeGradient"): {
        "model": _Parameter("reference", True, "heterogeneous_model"),
        "decision_X": _TENSOR,
        "utility": _CALLABLE,
        "X_evaluation_mask": _Parameter("boolean_tensor", True, "tensor"),
        "observation_noise": _Parameter("nullable_number_array", True),
        "num_particles": _INT,
        "num_fantasies": _INT,
        "seed": _INT,
        "abstain_utility": _Parameter("number", nullable=True),
    },
    ("acquisition", "ForecastAwareAcquisition"): {
        "acquisition": _component("acquisition", required=True),
        "context_indices": _REQUIRED_INT_LIST,
        "scenarios": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "log_utility": _BOOL,
        "scenario_acquisitions": _Parameter(
            "component_array",
            runtime_type="acquisition",
            component_kind="acquisition",
            nullable=True,
        ),
    },
    ("acquisition", "ForecastLogEI"): {
        **_ACQ_MODEL,
        "reference_X": _TENSOR,
        "context_indices": _REQUIRED_INT_LIST,
        "scenarios": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "q": _INT,
        "maximize": _BOOL,
        "mc_samples": _INT,
        "seed": _INT,
    },
    ("acquisition", "TemporalLogEHVI"): {
        **_ACQ_MODEL,
        "reference_X": _TENSOR,
        "ref_point": _TENSOR,
        "target_time": _Parameter("number", True),
        "time_dim": _INT,
        "objective_indices": _REQUIRED_INT_LIST,
        "constraint_indices": _INT_LIST,
        "mc_samples": _INT,
        "seed": _Parameter("integer", nullable=True),
    },
    ("acquisition", "ForecastLogEHVI"): {
        **_ACQ_MODEL,
        "reference_X": _TENSOR,
        "ref_point": _TENSOR,
        "context_indices": _REQUIRED_INT_LIST,
        "scenarios": _TENSOR,
        "target_time": _Parameter("number", True),
        "time_dim": _INT,
        "objective_indices": _REQUIRED_INT_LIST,
        "constraint_indices": _INT_LIST,
        "weights": _OPTIONAL_TENSOR,
        "mc_samples": _INT,
        "seed": _Parameter("integer", nullable=True),
    },
    ("acquisition", "TemporalClassificationAcquisition"): {
        **_ACQ_MODEL,
        "method": _STRING,
        "q": _INT,
        "num_samples": _INT,
        "beta": _NUMBER,
    },
    ("acquisition", "TemporalClassificationInformationGain"): {
        **_ACQ_MODEL,
        "reference_X": _TENSOR,
        "num_samples": _INT,
        "weights": _OPTIONAL_TENSOR,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "DynamicAcquisition"): {
        **_ACQ_MODEL,
        "method": _STRING,
        "q": _INT,
        "beta": _NUMBER,
        "best_f": _Parameter("number_or_tensor", runtime_type="tensor", nullable=True),
        "reference_X": _OPTIONAL_TENSOR,
        "maximize": _BOOL,
        "sampler": _component("sampler"),
    },
    ("acquisition", "qKnowledgeGradient"): {
        **_ACQ_MODEL,
        "num_fantasies": _INT,
        "sampler": _component("sampler"),
        "X_pending": _OPTIONAL_TENSOR,
        "current_value": _OPTIONAL_TENSOR,
    },
    ("acquisition", "qLogExpectedHypervolumeImprovement"): {
        **_ACQ_MODEL,
        "objective": _component("multi_output_objective"),
        "constraints": _Parameter("callable_array", nullable=True),
        "ref_point": _Parameter("number_array", True),
        "partitioning": _component("partitioning", required=True),
        "sampler": _component("sampler"),
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("partitioning", "FastNondominatedPartitioning"): {
        "ref_point": _TENSOR,
        "Y": _OPTIONAL_TENSOR,
    },
    ("acquisition", "qLogNoisyExpectedHypervolumeImprovement"): {
        **_ACQ_MODEL,
        "objective": _component("multi_output_objective"),
        "constraints": _Parameter("callable_array", nullable=True),
        "ref_point": _Parameter("number_array", True),
        "X_baseline": _TENSOR,
        "sampler": _component("sampler"),
        "X_pending": _OPTIONAL_TENSOR,
        "prune_baseline": _BOOL,
    },
    ("sampler", "SobolQMCNormalSampler"): {
        "sample_shape": _REQUIRED_INT_LIST,
        "seed": _Parameter("integer", nullable=True),
    },
    ("sampler", "IIDNormalSampler"): {
        "sample_shape": _REQUIRED_INT_LIST,
        "seed": _Parameter("integer", nullable=True),
    },
    ("objective", "CurveObjective"): {
        "grid": _TENSOR,
        "target": _OPTIONAL_TENSOR,
        "metric": _STRING,
        "weights": _OPTIONAL_TENSOR,
        "channel_weights": _OPTIONAL_TENSOR,
        "band": _OPTIONAL_TENSOR,
        "lower": _OPTIONAL_TENSOR,
        "upper": _OPTIONAL_TENSOR,
        "temperature": _NUMBER,
    },
    ("objective", "IdentityMCObjective"): {},
    ("objective", "LinearMCObjective"): {"weights": _TENSOR},
    ("constraint", "CandidateConstraints"): {
        "inequality_constraints": _Parameter("linear_constraints"),
        "equality_constraints": _Parameter("linear_constraints"),
        "nonlinear_inequality_constraints": _Parameter("nonlinear_constraints"),
        "nonlinear_equality_constraints": _Parameter("nonlinear_constraints"),
        "nonlinear_equality_tolerance": _NUMBER,
    },
    ("variable_space", "MixedVariableSpace"): {
        "bounds": _TENSOR,
        "integer_dims": _INT_LIST,
        "categorical_values": _Parameter("categorical_map"),
    },
    ("search_strategy", "SobolSearchStrategy"): _STRATEGY,
    ("search_strategy", "RandomSearchStrategy"): _STRATEGY,
    ("multi_region_state", "TuRBOMultiRegionState"): {
        "bounds": _TENSOR,
        "centers": _TENSOR,
        "batch_size": _INT,
        "states": _Parameter("component_array", runtime_type="state", component_kind="state"),
    },
    ("budget", "CostBudget"): {
        "total": _Parameter("number", True),
        "spent": _NUMBER,
    },
    ("optimizer", "ContextualOptimizer"): {
        "decision_indices": _REQUIRED_INT_LIST,
        "context_indices": _REQUIRED_INT_LIST,
        "bounds": _TENSOR,
        "optimizer": _STRING,
        "variable_space": _component("variable_space"),
        "constraints": _component("constraint"),
    },
    ("optimizer", "optimize_acqf_decoupled"): {
        "acq_function": _component("acquisition", required=True),
        "bounds": _TENSOR,
        "evaluation_masks": _Parameter("boolean_tensor", True, "tensor"),
        "q": _INT,
        "num_restarts": _INT,
        "raw_samples": _INT,
        "options": _Parameter("option_map", nullable=True),
        "batch_initial_conditions": _OPTIONAL_TENSOR,
        "output_costs": _OPTIONAL_TENSOR,
        "mask_costs": _OPTIONAL_TENSOR,
        "budget": _component("budget"),
        "cost_function": _Parameter("reference", runtime_type="callable", nullable=True),
        "constraints": _component("constraint"),
        "fixed_features": _Parameter("feature_map"),
        "max_mask_assignments": _INT,
        "variable_space": _component("variable_space"),
        "max_discrete_assignments": _INT,
        "strategy": _STRING,
        "optimizer": _STRING,
        "optimizer_options": _Parameter("option_map", nullable=True),
        "seed": _Parameter("integer", nullable=True),
        "mask_constraint": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    **{
        ("optimizer", name): {
            "objective": _CALLABLE,
            "bounds": _TENSOR,
            "population_size": _INT,
            "generations": _INT,
            "crossover_rate": _NUMBER,
            "mutation_rate": _NUMBER,
            "mutation_scale": _NUMBER,
            "seed": _Parameter("integer", nullable=True),
            "constraints": _component("constraint"),
            **extra,
        }
        for name, extra in (
            ("optimize_vector_nsga2", {}),
            (
                "optimize_vector_nsga2_mixed",
                {"variable_space": _component("variable_space", required=True)},
            ),
        )
    },
    ("outcome_constraint", "ContinuousConstraint"): {
        "output": _Parameter("integer_or_string", True),
        "threshold": _Parameter("number", True),
        "direction": _Parameter("constraint_direction"),
    },
    ("optimizer", "optimize_safe_acqf"): {
        "acq_function": _component("acquisition", required=True),
        "safety_model": _component("model", required=True),
        "bounds": _TENSOR,
        "constraints": _Parameter(
            "component_array", True, "outcome_constraint", "outcome_constraint"
        ),
        "beta": _NUMBER,
        "tolerance": _NUMBER,
        "num_samples": _INT,
        "seed": _Parameter("integer", nullable=True),
        "variable_space": _component("variable_space"),
        "q": _INT,
    },
    ("state", "TuRBOState"): {
        "dim": _INT,
        "batch_size": _INT,
        "length": _NUMBER,
        "length_min": _NUMBER,
        "length_max": _NUMBER,
        "success_counter": _INT,
        "failure_counter": _INT,
        "success_tolerance": _INT,
        "failure_tolerance": _Parameter("integer", nullable=True),
        "best_value": _NUMBER,
        "observed_best_value": _NUMBER,
        "restart_triggered": _BOOL,
        "restart_count": _INT,
    },
    ("search_strategy", "TuRBOStrategy"): {
        "bounds": _TENSOR,
        "center": _TENSOR,
        "state": _component("state"),
        "num_restarts": _INT,
        "raw_samples": _INT,
        "options": _Parameter("option_map", nullable=True),
        "sequential": _BOOL,
        "dimension_weights": _OPTIONAL_TENSOR,
        "optimizer": _STRING,
        "seed": _Parameter("integer", nullable=True),
        "optimizer_options": _Parameter("option_map", nullable=True),
    },
    ("optimizer", "optimize_acqf_at_time"): {
        "acq_function": _component("acquisition", required=True),
        "bounds": _TENSOR,
        "target_time": _Parameter("number", True),
        "decision_time": _Parameter("number", True),
        "time_dim": _INT,
        "context_indices": _INT_LIST,
        "context": _OPTIONAL_TENSOR,
        "q": _INT,
        "optimizer": _STRING,
        "variable_space": _component("variable_space"),
        "constraints": _component("constraint"),
        "num_restarts": _INT,
        "raw_samples": _INT,
        "seed": _INT,
        "options": _Parameter("option_map", nullable=True),
    },
    ("model_proposal", "select_dynamic_thompson_candidates"): {
        **_ACQ_MODEL,
        "choices": _TENSOR,
        "decision_time": _Parameter("number", True),
        "target_time": _Parameter("number", True),
        "time_dim": _INT,
        "q": _INT,
        "maximize": _BOOL,
        "constraints": _component("constraint"),
    },
    ("analysis", "quadrature_propagate"): {
        **_ANALYSIS,
        "input_distribution": _DISTRIBUTION,
        "order": _INT,
        "max_nodes": _INT,
        "include_model_uncertainty": _BOOL,
        "observation_noise": _BOOL,
        "quantile_levels": _Parameter("number_array"),
    },
    ("analysis", "polynomial_chaos"): {
        **_ANALYSIS,
        "input_distribution": _DISTRIBUTION,
        "degree": _INT,
        "order": _Parameter("integer", nullable=True),
        "max_nodes": _INT,
        "max_terms": _INT,
    },
    ("analysis", "shapley_effects"): {
        **_ANALYSIS,
        **_SAMPLING,
        "input_distribution": _DISTRIBUTION,
        "max_evaluations": _INT,
    },
    ("analysis", "gaussian_mixture_information_gain"): {
        "means": _TENSOR,
        "covariances": _TENSOR,
        "base_samples": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "groups": _Parameter("tensor", runtime_type="tensor", nullable=True, integer_tensor=True),
    },
    ("analysis", "ensemble_assimilation"): {
        "times": _TENSOR,
        "observations": _TENSOR,
        "initial_mean": _TENSOR,
        "initial_covariance": _TENSOR,
        "transition": _CALLABLE,
        "observation": _CALLABLE,
        "process_covariance": _CALLABLE,
        "observation_covariance": _TENSOR,
        "ensemble_size": _Parameter("integer", nullable=True),
        "unscented_parameters": _Parameter("number_array", nullable=True),
    },
    ("model", "StructuralCausalModel"): {
        "graph": _component("causal_graph", required=True),
        "equations": _Parameter("callable_map", True),
    },
    ("model", "GPStructuralCausalModel"): {
        "graph": _component("causal_graph", required=True),
        "observations": _Parameter("reference_array", True, "causal_observation"),
        "mechanism_factory": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("model", "InterventionGPSurrogate"): {
        "graph": _component("causal_graph", required=True),
        "outcome": _REQUIRED_STRING,
        "intervention_nodes": _Parameter("causal_node_array", True),
        "observations": _Parameter("reference_array", True, "causal_observation"),
    },
    ("causal_model", "StructuralCausalModel"): {
        "graph": _component("causal_graph", required=True),
        "equations": _Parameter("callable_map", True),
    },
    **{
        ("search_strategy", name): {
            "bounds": _TENSOR,
            "embedding_dim": _REQUIRED_INT,
            "seed": _Parameter("integer", nullable=True),
            "num_restarts": _INT,
            "options": _Parameter("option_map", nullable=True),
            "sequential": _BOOL,
            "constraints": _component("constraint"),
            **({"embedded_bound": _NUMBER, "raw_samples": _INT} if name != "ALEBOStrategy" else {}),
        }
        for name in ("ALEBOStrategy", "HeSBOStrategy", "REMBOStrategy")
    },
    ("baxus_state", "BAxUSState"): {
        "dim": _REQUIRED_INT,
        "eval_budget": _REQUIRED_INT,
        "new_bins_on_split": _INT,
        "target_dim": _Parameter("integer", nullable=True),
        "length": _NUMBER,
        "length_init": _NUMBER,
        "length_min": _NUMBER,
        "length_max": _NUMBER,
        "success_counter": _INT,
        "failure_counter": _INT,
        "success_tolerance": _INT,
        "best_value": _NUMBER,
        "restart_triggered": _BOOL,
    },
    **{
        ("search_strategy", name): {
            "bounds": _TENSOR,
            "state": _component("baxus_state", required=True),
            "seed": _Parameter("integer", nullable=True),
            "num_restarts": _INT,
            "raw_samples": _INT,
            "options": _Parameter("option_map", nullable=True),
            "sequential": _BOOL,
            "constraints": _component("constraint"),
            **extra,
        }
        for name, extra in (
            ("BAxUSStrategy", {}),
            (
                "BAxUSThompsonSamplingStrategy",
                {"n_candidates": _Parameter("integer", nullable=True)},
            ),
        )
    },
    ("search_strategy", "MixedSpaceStrategy"): {
        "bounds": _TENSOR,
        "fixed_features_list": _Parameter("feature_map_array", True),
        "num_restarts": _INT,
        "raw_samples": _Parameter("integer", nullable=True),
        "options": _Parameter("option_map", nullable=True),
        "constraints": _component("constraint"),
        "batch_initial_conditions": _OPTIONAL_TENSOR,
        "ic_generator": _Parameter("reference", runtime_type="callable", nullable=True),
        "ic_gen_kwargs": _Parameter("option_map", nullable=True),
    },
    ("search_strategy", "TreeEnsembleSearchStrategy"): {
        **_STRATEGY,
        "integer_dims": _INT_LIST,
        "categorical_values": _Parameter("categorical_map", nullable=True),
    },
    ("search_strategy", "LatentSpaceStrategy"): {
        "bounds": _TENSOR,
        "reconstruction": _Parameter("reference", True, "latent_reconstruction"),
        "num_restarts": _INT,
        "raw_samples": _INT,
        "options": _Parameter("option_map", nullable=True),
        "sequential": _BOOL,
        "constraints": _component("constraint"),
    },
    ("search_strategy", "OriginalSpaceStrategy"): {
        "bounds": _TENSOR,
        "num_restarts": _INT,
        "raw_samples": _Parameter("integer", nullable=True),
        "sequential": _BOOL,
        "constraints": _component("constraint"),
        "fixed_features": _Parameter("feature_map"),
        "batch_initial_conditions": _OPTIONAL_TENSOR,
    },
    ("acquisition", "FunctionalVarianceReduction"): {
        **_ACQ_MODEL,
        "points": _TENSOR,
        "coefficients": _TENSOR,
    },
    ("acquisition", "qPosteriorVariance"): {**_ACQ_MODEL, "output_index": _INT},
    ("acquisition", "qPosteriorStd"): {**_ACQ_MODEL, "output_index": _INT},
    **{
        ("acquisition", name): {
            **_ACQ_MODEL,
            "target_X": _TENSOR,
            "observation_noise": _NUMBER_OR_TENSOR,
            "target_weights": _OPTIONAL_TENSOR,
        }
        for name in (
            "ExpectedPredictiveInformationGain",
            "qExpectedPredictiveInformationGain",
        )
    },
    ("acquisition", "qJointExpectedPredictiveInformationGain"): {
        **_ACQ_MODEL,
        "target_X": _TENSOR,
        "observation_noise": _NUMBER_OR_TENSOR,
        "target_weights": _OPTIONAL_TENSOR,
        "candidate_noise_function": _Parameter("reference", runtime_type="callable", nullable=True),
        "target_noise_function": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("acquisition", "qConditionalExpectedPredictiveInformationGain"): {
        **_ACQ_MODEL,
        "target_X": _TENSOR,
        "observation_noise": _NUMBER_OR_TENSOR,
        "target_weights": _OPTIONAL_TENSOR,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "qGaussianParameterInformationGain"): _PARAMETER_DESIGN,
    ("acquisition", "qGaussianOptimalDesign"): {
        **_PARAMETER_DESIGN,
        "criterion": _STRING,
        "target_sensitivities": _OPTIONAL_TENSOR,
        "target_weights": _OPTIONAL_TENSOR,
    },
    ("acquisition", "qVariationalBayesianInformationGain"): {
        "distribution_function": _CALLABLE,
        "sample_function": _CALLABLE,
        "outer_samples": _TENSOR,
        "base_samples": _TENSOR,
        "prior": _DISTRIBUTION,
        "proposal_function": _CALLABLE,
        "estimator": _STRING,
        "proposal_sample_function": _Parameter("reference", runtime_type="callable", nullable=True),
        "proposal_base_samples": _OPTIONAL_TENSOR,
        "paired_log_likelihood": _Parameter("reference", runtime_type="callable", nullable=True),
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "qGoalOrientedInformationGain"): {
        "distribution_function": _CALLABLE,
        "sample_function": _CALLABLE,
        "particles": _TENSOR,
        "base_samples": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "groups": _Parameter("tensor", runtime_type="tensor", nullable=True, integer_tensor=True),
        "target_values": _OPTIONAL_TENSOR,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "qExpectedValueOfSampleInformation"): {
        "distribution_function": _CALLABLE,
        "sample_function": _CALLABLE,
        "particles": _TENSOR,
        "base_samples": _TENSOR,
        "utilities": _OPTIONAL_TENSOR,
        "losses": _OPTIONAL_TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "qTwoStageExpectedValueOfSampleInformation"): {
        "distribution_function": _CALLABLE,
        "sample_function": _CALLABLE,
        "particles": _TENSOR,
        "base_samples": _TENSOR,
        "followup_designs": _TENSOR,
        "followup_base_samples": _TENSOR,
        "utilities": _OPTIONAL_TENSOR,
        "losses": _OPTIONAL_TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "followup_costs": _OPTIONAL_TENSOR,
        "allow_stop": _BOOL,
    },
    ("acquisition", "ExperimentalDesignCost"): {
        "acquisition": _component("acquisition", required=True),
        "cost": _CALLABLE,
        "mode": _STRING,
        "cost_weight": _NUMBER,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "RobustExperimentalDesign"): {
        "acquisitions": _Parameter("component_array", True, "acquisition", "acquisition"),
        "risk": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("acquisition", "CalibrationInformationGain"): {
        "calibration": _Parameter("reference", True, "gaussian_calibration"),
        "parameter_posterior": _Parameter("reference", True, "multivariate_normal"),
        "observation_variance": _Parameter("number", True),
        "jitter": _NUMBER,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "ParticleCalibrationInformationGain"): {
        "calibration": _Parameter("reference", True, "gaussian_calibration"),
        "parameter_samples": _TENSOR,
        "observation_variance": _Parameter("number", True),
        "base_samples": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "jitter": _NUMBER,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "ModelDiscriminationInformationGain"): {
        "calibrations": _Parameter("reference_array", True, "gaussian_calibration"),
        "parameter_samples": _Parameter("tensor_list", True),
        "model_probabilities": _TENSOR,
        "observation_variance": _Parameter("number", True),
        "base_samples": _TENSOR,
        "jitter": _NUMBER,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "PiBO"): {
        "acquisition": _component("acquisition", required=True),
        "prior_module": _Parameter("reference", True, "torch_module"),
        "iteration": _REQUIRED_INT,
        "beta": _NUMBER,
        "log": _BOOL,
        "X_pending": _OPTIONAL_TENSOR,
    },
    ("acquisition", "ColaBO"): {
        **_ACQ_MODEL,
        "bounds": _TENSOR,
        "best_f": _REQUIRED_NUMBER_OR_TENSOR,
        "num_samples": _INT,
        "raw_samples": _INT,
        "num_restarts": _INT,
        "location_log_prior": _Parameter("reference", runtime_type="callable", nullable=True),
        "value_log_prior": _Parameter("reference", runtime_type="callable", nullable=True),
    },
    ("acquisition", "qParticleInformationGain"): {
        "prediction": _CALLABLE,
        "base_samples": _TENSOR,
        "weights": _OPTIONAL_TENSOR,
        "X_pending": _OPTIONAL_TENSOR,
        "groups": _Parameter("tensor", runtime_type="tensor", nullable=True, integer_tensor=True),
    },
    ("acquisition", "qBayesianInformationGain"): {
        "distribution_function": _CALLABLE,
        "sample_function": _CALLABLE,
        "outer_samples": _TENSOR,
        "contrast_samples": _TENSOR,
        "base_samples": _TENSOR,
        "estimator": _STRING,
        "X_pending": _OPTIONAL_TENSOR,
    },
    **{
        ("acquisition", name): _ACQ_MODEL
        for name in (
            "PredictiveEntropy",
            "qPredictiveEntropy",
            "MarginUncertainty",
            "qMarginUncertainty",
        )
    },
    **{
        ("acquisition", name): {**_ACQ_MODEL, "num_samples": _INT}
        for name in ("BALD", "qBALD", "ProbabilityVariance", "qProbabilityVariance")
    },
    ("distribution", "Normal"): {
        "loc": _REQUIRED_NUMBER_OR_TENSOR,
        "scale": _REQUIRED_NUMBER_OR_TENSOR,
    },
    ("distribution", "Uniform"): {
        "low": _REQUIRED_NUMBER_OR_TENSOR,
        "high": _REQUIRED_NUMBER_OR_TENSOR,
    },
    ("distribution", "MultivariateNormal"): {
        "loc": _TENSOR,
        "covariance_matrix": _TENSOR,
    },
    ("distribution", "Independent"): {
        "base_distribution": _DISTRIBUTION,
        "reinterpreted_batch_ndims": _REQUIRED_INT,
    },
    ("analysis", "propagate_uncertainty"): {
        **_ANALYSIS,
        **_SAMPLING,
        "input_distribution": _Parameter(
            "distribution_or_tensor", True, "distribution_or_tensor", "distribution"
        ),
        "include_model_uncertainty": _BOOL,
        "observation_noise": _BOOL,
        "quantile_levels": _Parameter("number_array"),
        "weights": _OPTIONAL_TENSOR,
    },
    ("analysis", "threshold_probability"): {
        **_ANALYSIS,
        "input_distribution": _DISTRIBUTION,
        "threshold": _Parameter("number", True),
        "n_samples": _INT,
        "seed": _INT,
        "upper": _BOOL,
        "predictive": _BOOL,
        "observation_noise": _BOOL,
        "proposal": _component("distribution"),
        "confidence_level": _NUMBER,
    },
    ("analysis", "sobol_indices"): {
        **_ANALYSIS,
        **_SAMPLING,
        "input_distribution": _DISTRIBUTION,
    },
    ("analysis", "morris_indices"): {
        **_ANALYSIS,
        "bounds": _TENSOR,
        "n_trajectories": _INT,
        "num_levels": _INT,
        "seed": _INT,
    },
    ("analysis", "local_sensitivity"): {
        **_ANALYSIS,
        "X": _TENSOR,
        "dims": _INT_LIST,
        "method": _STRING,
        "step": _NUMBER,
    },
    ("analysis", "gaussian_parameter_information_gain"): {
        "sensitivity": _TENSOR,
        "parameter_covariance": _TENSOR,
        "observation_covariance": _TENSOR,
    },
    ("analysis", "gaussian_parameter_posterior_covariance"): {
        "sensitivity": _TENSOR,
        "parameter_covariance": _TENSOR,
        "observation_covariance": _TENSOR,
    },
    ("inverse_forward", "LinearObservation"): {"matrix": _TENSOR},
    ("inverse_forward", "BoTorchForward"): {
        **_ACQ_MODEL,
        "input_map": _OPTIONAL_CALLABLE,
        "coordinate_grid": _OPTIONAL_TENSOR,
        "target_fidelities": _Parameter("feature_map", nullable=True),
    },
    ("inverse_problem", "InverseProblem"): {
        "parameter_dim": _REQUIRED_INT,
        "observed": _TENSOR,
        "forward": _Parameter("component", True, "callable", "inverse_forward"),
        "bounds": _OPTIONAL_TENSOR,
        "mask": _Parameter("reference", runtime_type="tensor", nullable=True),
        "observation_operator": _OPTIONAL_CALLABLE,
    },
    ("inverse_posterior", "InversePosterior"): {
        "problem": _INVERSE_PROBLEM,
        "prior": _DISTRIBUTION,
        "noise": _Parameter("distribution_or_tensor", True, "inverse_noise", "distribution"),
        "transform": _Parameter("reference", runtime_type="inverse_transform", nullable=True),
        "marginalize_surrogate": _BOOL,
        "discrepancy_covariance": _OPTIONAL_TENSOR,
        "max_covariance_bytes": _OPTIONAL_INT,
        "quadrature_order": _OPTIONAL_INT,
    },
    ("analysis", "fit_inverse_least_squares"): {
        "problem": _INVERSE_PROBLEM,
        "starts": _TENSOR,
        "max_iter": _INT,
    },
    ("analysis", "fit_inverse_map"): {
        "posterior": _INVERSE_POSTERIOR,
        "starts": _TENSOR,
        "max_iter": _INT,
    },
    ("analysis", "inverse_identifiability"): {
        "problem": _INVERSE_PROBLEM,
        "theta": _TENSOR,
        "covariance": _OPTIONAL_TENSOR,
        "relative_tolerance": _NUMBER,
    },
    ("analysis", "evaluate_surrogate"): {
        "problem": _INVERSE_PROBLEM,
        "theta": _TENSOR,
        "max_covariance_bytes": _OPTIONAL_INT,
    },
    ("analysis", "sample_inverse_smc"): {
        "posterior": _INVERSE_POSTERIOR,
        "seed": _REQUIRED_INT,
        "num_particles": _INT,
        "ess_fraction": _NUMBER,
        "move_steps": _INT,
        "max_stages": _INT,
    },
    ("analysis", "sample_inverse_pyro"): {
        "posterior": _INVERSE_POSTERIOR,
        "initial": _TENSOR,
        "seed": _REQUIRED_INT,
        "method": _Parameter("string", choices=("hmc", "nuts")),
        "num_samples": _INT,
        "warmup": _INT,
        "target_accept_prob": _NUMBER,
        "trajectory_length": _Parameter("number", nullable=True),
    },
    ("analysis", "inverse_chain_diagnostics"): {"samples": _TENSOR},
    ("analysis", "sample_rejection_abc"): {
        "problem": _INVERSE_PROBLEM,
        "prior": _DISTRIBUTION,
        "num_proposals": _REQUIRED_INT,
        "tolerance": _Parameter("number", True),
        "seed": _REQUIRED_INT,
        "summary": _OPTIONAL_CALLABLE,
        "distance": _OPTIONAL_CALLABLE,
    },
    ("analysis", "gaussian_synthetic_log_likelihood"): {
        "problem": _INVERSE_PROBLEM,
        "theta": _TENSOR,
        "num_replicates": _REQUIRED_INT,
        "seed": _REQUIRED_INT,
        "summary": _OPTIONAL_CALLABLE,
    },
    ("analysis", "fit_inverse_sbi"): {
        "problem": _INVERSE_PROBLEM,
        "prior": _DISTRIBUTION,
        "method": _Parameter("string", True, choices=("SNPE", "SNLE", "SNRE")),
        "num_simulations": _REQUIRED_INT,
        "seed": _REQUIRED_INT,
        "max_num_epochs": _INT,
        "summary": _OPTIONAL_CALLABLE,
    },
    ("analysis", "fit_calibration_map"): {
        "log_density": _CALLABLE,
        "initial": _TENSOR,
        "max_iter": _INT,
    },
    ("analysis", "rolling_temperature_calibration"): {
        "probabilities": _TENSOR,
        "targets": _LABELS,
        "origin_times": _TENSOR,
        "target_times": _TENSOR,
        "available_times": _OPTIONAL_TENSOR,
        "min_count": _INT,
        "max_count": _INT,
        "max_iter": _INT,
    },
    ("analysis", "autoregressive_features"): {
        "times": _TENSOR,
        "values": _TENSOR,
        "response_lags": _REQUIRED_INT_LIST,
        "exogenous": _OPTIONAL_TENSOR,
        "exogenous_lags": _INT_LIST,
        "available_times": _OPTIONAL_TENSOR,
        "exogenous_available_times": _OPTIONAL_TENSOR,
    },
    ("coordinates", "AffinePhysicsCoordinates"): {
        "input_offset": _NUMBER_OR_TENSOR,
        "input_scale": _NUMBER_OR_TENSOR,
        "output_offset": _NUMBER_OR_TENSOR,
        "output_scale": _NUMBER_OR_TENSOR,
    },
    ("mean", "PhysicsMean"): {
        "physical_model": _CALLABLE,
        "coordinates": _component("coordinates"),
    },
    ("kernel", "PhysicalFeatureKernel"): {
        "base_kernel": _component("kernel", required=True),
        "feature_map": _CALLABLE,
        "coordinates": _component("coordinates"),
    },
    ("kernel", "FiniteGroupInvariantKernel"): {
        "base_kernel": _component("kernel", required=True),
        "matrices": _TENSOR,
        "coordinates": _component("coordinates"),
    },
    ("kernel", "PhysicalGibbsKernel"): {
        "local_lengthscale": _CALLABLE,
        "coordinates": _component("coordinates"),
    },
    ("kernel", "make_temporal_kernel"): {
        "kind": _REQUIRED_STRING,
        "time_dim": _INT,
        "period_length": _NUMBER,
        "lengthscale": _NUMBER,
        "local_lengthscale": _NUMBER,
        "nu": _NUMBER,
        "num_mixtures": _INT,
    },
    ("causal_graph", "CausalGraph"): {"parents": _Parameter("parent_map", True)},
    ("intervention", "HardIntervention"): {"values": _Parameter("named_numbers", True)},
    ("problem", "ProblemSpec"): {
        "purpose": _REQUIRED_STRING,
        "input_type": _STRING,
        "task_type": _STRING,
        "output_type": _STRING,
        "objective_type": _Parameter("string", nullable=True),
        "observation_kind": _STRING,
        "q": _INT,
        "multi_fidelity": _BOOL,
        "structured_output": _BOOL,
        "high_dimensional": _BOOL,
        "robust": _BOOL,
        "preference": _BOOL,
        "constrained": _BOOL,
        "candidate_constrained": _BOOL,
        "decoupled": _BOOL,
        "masked_pending": _BOOL,
        "temporal": _BOOL,
        "deadline_aware": _BOOL,
        "forecast_context": _BOOL,
        "fidelity_granularity": _Parameter("string", nullable=True),
    },
    ("search_space", "SearchSpace"): {"bounds": _Parameter("named_space", True)},
    ("study", "Study"): {
        "search_space": _component("search_space", required=True),
        "model": _Parameter("study_selection", True, component_kind="model"),
        "acquisition": _Parameter("study_selection", True, component_kind="acquisition"),
        "optimizer": _Parameter("study_selection", True, component_kind="optimizer"),
        "direction": _STRING,
        "n_initial_trials": _INT,
        "seed": _Parameter("integer", nullable=True),
        "constraints": _component("constraint"),
    },
    **{
        ("optimizer", name): _OPTIMIZER
        for name in (
            "botorch",
            "sobol",
            "random",
            "de",
            "ga",
            "pso",
            "cmaes",
            "hybrid",
            "torch_adam",
            "torch_adamw",
            "torch_sgd",
        )
    },
}
_MAX_DEPTH = 32


def _fail(path: str, message: str) -> None:
    raise ConfigurationError(f"{path}: {message}")


def _object(value: Any, path: str) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        _fail(path, "expected an object with string keys")
    return value


def _exact_keys(value: dict[str, Any], required: set[str], allowed: set[str], path: str) -> None:
    unknown = value.keys() - allowed
    if unknown:
        _fail(path, f"unknown fields: {sorted(unknown)}")
    missing = required - value.keys()
    if missing:
        _fail(path, f"missing fields: {sorted(missing)}")


def _contract(kind: Any, name: Any, path: str) -> dict[str, _Parameter]:
    if type(kind) is not str or type(name) is not str:
        _fail(path, "kind and type must be strings")
    contract = _CONTRACTS.get((kind, name))
    if contract is None:
        _fail(path, f"unsupported configuration component {kind!r}/{name!r}")
    return contract


def list_configuration_kinds() -> tuple[str, ...]:
    """List categories with explicit portable configuration contracts."""
    return tuple(sorted({kind for kind, _ in _CONTRACTS}))


def list_configurable_components(kind: str) -> tuple[str, ...]:
    """List explicitly supported configuration IDs, not every discovered name."""
    return tuple(sorted(name for category, name in _CONTRACTS if category == kind))


def _reference(value: Any, path: str) -> str:
    obj = _object(value, path)
    _exact_keys(obj, {"$ref"}, {"$ref"}, path)
    name = obj["$ref"]
    if type(name) is not str or not name.strip():
        _fail(path, "reference must be a nonempty string")
    return name


def _validate(value: Any, path: str, depth: int, expected_kind: str | None = None) -> None:
    if depth > _MAX_DEPTH:
        _fail(path, "configuration nesting limit exceeded")
    obj = _object(value, path)
    keys = {"version", "kind", "type", "params"}
    _exact_keys(obj, keys, keys, path)
    if type(obj["version"]) is not int or obj["version"] != 1:
        _fail(path, "unsupported configuration version")
    kind, name = obj["kind"], obj["type"]
    contract = _contract(kind, name, path)
    if expected_kind is not None and kind != expected_kind:
        _fail(path, f"expected component kind {expected_kind!r}")
    params = _object(obj["params"], f"{path}.params")
    required = {key for key, spec in contract.items() if spec.required}
    _exact_keys(params, required, set(contract), f"{path}.params")
    for key, param in params.items():
        _validate_parameter(param, contract[key], f"{path}.params.{key}", depth)


def _validate_parameter(param: Any, spec: _Parameter, path: str, depth: int) -> None:
    if param is None and spec.nullable:
        return
    if spec.kind == "reference":
        _reference(param, path)
    elif spec.kind == "outcome_bounds":
        obj = _object(param, path)
        if not obj:
            _fail(path, "expected at least one outcome constraint")
        for key, bounds in obj.items():
            if not key.isascii() or not key.isdecimal() or str(int(key)) != key:
                _fail(path, "outcome indices must be canonical nonnegative integer strings")
            if (
                type(bounds) is not list
                or len(bounds) != 2
                or not all(item is None or _finite_number(item) for item in bounds)
                or all(item is None for item in bounds)
            ):
                _fail(path, "expected a lower and upper bound, with at least one finite value")
            lower, upper = bounds
            if lower is not None and upper is not None and lower > upper:
                _fail(path, "outcome lower bound must not exceed upper bound")
    elif spec.kind == "tensor_map":
        obj = _object(param, path)
        if not obj:
            _fail(path, "expected a nonempty dimension map")
        for key, item in obj.items():
            if not key.isascii() or not key.isdecimal() or str(int(key)) != key:
                _fail(path, "dimension keys must be canonical nonnegative integer strings")
            _validate_tensor(item, _TENSOR, f"{path}.{key}")
    elif spec.kind == "causal_node_array":
        if (
            type(param) is not list
            or not param
            or any(type(item) is not str or not item.strip() for item in param)
        ):
            _fail(path, "expected a nonempty array of node names")
    elif spec.kind == "temporal_family_array":
        if (
            type(param) is not list
            or not param
            or any(
                type(item) is not str
                or item not in ("regression", "binary", "multiclass", "ordinal")
                for item in param
            )
        ):
            _fail(path, "expected a nonempty array of temporal observation families")
    elif spec.kind == "nullable_integer_array":
        if (
            type(param) is not list
            or not param
            or any(item is not None and type(item) is not int for item in param)
        ):
            _fail(path, "expected a nonempty array of integers or null")
    elif spec.kind == "nullable_string_array":
        if type(param) is not list or not all(
            item is None or (type(item) is str and item.strip()) for item in param
        ):
            _fail(path, "expected an array of nonblank strings or null")
    elif spec.kind == "nullable_number_array":
        if (
            type(param) is not list
            or not param
            or not all(item is None or _finite_number(item) for item in param)
        ):
            _fail(path, "expected a nonempty array of finite numbers or null")
    elif spec.kind == "callable_map":
        for key, item in _object(param, path).items():
            _reference(item, f"{path}.{key}")
    elif spec.kind == "nullable_callable_array":
        if type(param) is not list or not param:
            _fail(path, "expected a nonempty array of callable references or null")
        for index, item in enumerate(param):
            if item is not None:
                _reference(item, f"{path}[{index}]")
    elif spec.kind == "reference_array":
        if type(param) is not list or not param:
            _fail(path, "expected a nonempty array of references")
        for index, item in enumerate(param):
            _reference(item, f"{path}[{index}]")
    elif spec.kind == "callable_array":
        if type(param) is not list:
            _fail(path, "expected an array of callable references")
        for index, item in enumerate(param):
            _reference(item, f"{path}[{index}]")
    elif spec.kind == "boolean_tensor":
        if type(param) is dict:
            _reference(param, path)
        elif (
            type(param) is not list
            or not param
            or any(type(row) is not list or not row for row in param)
            or any(len(row) != len(param[0]) for row in param)
            or any(type(item) is not bool for row in param for item in row)
        ):
            _fail(path, "expected a nonempty rectangular boolean matrix")
    elif spec.kind == "integer_or_string":
        if type(param) is not int and (type(param) is not str or not param.strip()):
            _fail(path, "expected an integer or nonempty string")
    elif spec.kind == "constraint_direction":
        if param not in ("less_than_or_equal", "greater_than_or_equal"):
            _fail(path, "unknown constraint direction")
    elif spec.kind == "tensor":
        _validate_tensor(param, spec, path)
    elif spec.kind == "number_or_tensor":
        if not _finite_number(param):
            _validate_tensor(param, spec, path)
    elif spec.kind in ("model_or_callable", "distribution_or_tensor"):
        if spec.kind == "distribution_or_tensor" and type(param) is list:
            _validate_tensor(param, spec, path)
        elif type(param) is dict and "$ref" in param:
            _reference(param, path)
        else:
            _validate(param, path, depth + 1, spec.component_kind)
    elif spec.kind == "option_map":
        _validate_option_map(param, path, depth)
    elif spec.kind == "named_space":
        _validate_named_space(param, path)
    elif spec.kind == "study_selection":
        _validate_study_selection(param, spec.component_kind, path, depth)
    elif spec.kind == "string":
        if type(param) is not str or not param.strip():
            _fail(path, "expected a nonempty string")
        if spec.choices and param not in spec.choices:
            _fail(path, f"expected one of {spec.choices}")
    elif spec.kind == "number_array":
        if type(param) is not list or not all(map(_finite_number, param)):
            _fail(path, "expected a finite numeric array")
    elif spec.kind in ("parent_map", "named_numbers"):
        _validate_named_map(param, spec.kind, path)
    elif spec.kind in ("component", "component_array"):
        if spec.kind == "component_array":
            if type(param) is not list or not param:
                _fail(path, "expected a nonempty component array")
            for index, item in enumerate(param):
                _validate_parameter(
                    item, _component(spec.component_kind, required=True), f"{path}[{index}]", depth
                )
        elif type(param) is dict and "$ref" in param:
            _reference(param, path)
        else:
            _validate(param, path, depth + 1, spec.component_kind)
    elif spec.kind == "hierarchy_map":
        for parent, branches in _object(param, path).items():
            if not parent.isascii() or not parent.isdecimal() or str(int(parent)) != parent:
                _fail(path, "parent keys must be canonical nonnegative integer strings")
            seen = set()
            for level, children in _object(branches, f"{path}.{parent}").items():
                try:
                    number = float(level)
                except ValueError:
                    _fail(path, "hierarchy levels must be finite numeric strings")
                if not math.isfinite(number) or number in seen:
                    _fail(path, "hierarchy levels must be finite and numerically distinct")
                seen.add(number)
                if type(children) is not list or not all(map(_valid_index, children)):
                    _fail(path, "hierarchy children must be nonnegative integer arrays")
    elif spec.kind in ("index_map", "index_lists", "tensor_list"):
        if spec.kind == "index_map":
            rows = list(_object(param, path).values())
        else:
            if type(param) is not list or not param:
                _fail(path, "expected a nonempty array")
            rows = param
        for index, row in enumerate(rows):
            location = f"{path}[{index}]"
            if spec.kind == "tensor_list":
                _validate_tensor(row, _TENSOR, location)
            elif type(row) is not list or not all(map(_valid_index, row)):
                _fail(location, "expected nonnegative integer indices")
    elif spec.kind == "feature_map_array":
        if type(param) is not list or not param:
            _fail(path, "expected a nonempty fixed feature array")
        for index, item in enumerate(param):
            _validate_dimension_map(item, "feature_map", f"{path}[{index}]")
    elif spec.kind in ("categorical_map", "feature_map"):
        _validate_dimension_map(param, spec.kind, path)
    elif spec.kind == "linear_constraints":
        _validate_linear_constraints(param, path)
    elif spec.kind == "nonlinear_constraints":
        if type(param) is not list:
            _fail(path, "expected a nonlinear constraint array")
        for index, item in enumerate(param):
            location = f"{path}[{index}]"
            obj = _object(item, location)
            keys = {"function", "is_intrapoint"}
            _exact_keys(obj, keys, keys, location)
            _reference(obj["function"], f"{location}.function")
            if type(obj["is_intrapoint"]) is not bool:
                _fail(location, "is_intrapoint must be a boolean")
    elif spec.kind == "integer_or_tensor":
        if type(param) is not int:
            _validate_tensor(param, spec, path)
    elif spec.kind == "integer":
        if type(param) is not int:
            _fail(path, "expected an integer")
    elif spec.kind == "integer_array":
        if type(param) is not list or any(type(item) is not int for item in param):
            _fail(path, "expected an integer array")
    elif spec.kind == "boolean":
        if type(param) is not bool:
            _fail(path, "expected a boolean")
    elif spec.kind == "number" and (
        type(param) not in (int, float) or (type(param) is float and not math.isfinite(param))
    ):
        _fail(path, "expected a finite number")


def _validate_option_map(value: Any, path: str, depth: int) -> None:
    if depth > _MAX_DEPTH:
        _fail(path, "option nesting limit exceeded")
    for key, item in _object(value, path).items():
        location = f"{path}.{key}"
        if type(item) is dict:
            _validate_option_map(item, location, depth + 1)
        elif item is not None and type(item) not in (str, bool) and not _finite_number(item):
            _fail(location, "expected a JSON scalar or nested option object")


def _finite_number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _tensor_shape(value: Any, integer: bool, path: str, depth: int = 0) -> tuple[int, ...]:
    if depth > _MAX_DEPTH:
        _fail(path, "tensor nesting limit exceeded")
    if type(value) is list:
        if not value:
            return (0,)
        shape = _tensor_shape(value[0], integer, path, depth + 1)
        for index, item in enumerate(value[1:], 1):
            if _tensor_shape(item, integer, f"{path}[{index}]", depth + 1) != shape:
                _fail(path, "tensor arrays must be rectangular")
        return (len(value), *shape)
    if integer:
        if type(value) is not int or not -(2**63) <= value < 2**63:
            _fail(path, "expected an int64 label")
    else:
        if not _finite_number(value):
            _fail(path, "expected a finite numeric tensor array")
        if type(value) is int and abs(value) > 2**53:
            _fail(path, "integer is not safely representable as float64")
    return ()


def _validate_tensor(value: Any, spec: _Parameter, path: str) -> None:
    if type(value) is dict:
        _reference(value, path)
    elif type(value) is list:
        _tensor_shape(value, spec.integer_tensor, path)
    else:
        _fail(path, "expected a numeric array or runtime reference object")


# Study owns training observations, thresholds, pending points and domain inputs.
# Restrict this first workflow route to native scalar regression components.
_STUDY_NAMES = {
    "model": ("SingleTaskGP", "MixedSingleTaskGP", "SingleTaskVariationalGP"),
    "acquisition": (
        "LogExpectedImprovement",
        "ExpectedImprovement",
        "ProbabilityOfImprovement",
        "UpperConfidenceBound",
        "PosteriorMean",
        "qLogExpectedImprovement",
        "qLogNoisyExpectedImprovement",
        "qUpperConfidenceBound",
        "qExpectedImprovement",
        "qNoisyExpectedImprovement",
        "qSimpleRegret",
    ),
    "optimizer": (
        "botorch",
        "cmaes",
        "de",
        "ga",
        "hybrid",
        "pso",
        "random",
        "sobol",
        "torch_adam",
        "torch_adamw",
        "torch_sgd",
    ),
}
_STUDY_OWNED = {
    "model": {"train_X", "train_Y", "train_Yvar", "cat_dims"},
    "acquisition": {"model", "best_f", "X_baseline", "X_pending", "maximize"},
    "optimizer": {
        "acq_function",
        "bounds",
        "q",
        "variable_space",
        "constraints",
        "integer_dims",
        "categorical_values",
        "fixed_features",
        "batch_initial_conditions",
    },
}


def _study_contract(kind: str, name: str, path: str) -> dict[str, _Parameter]:
    if name not in _STUDY_NAMES[kind]:
        _fail(path, f"unsupported scalar Study {kind}: {name!r}")
    return {
        key: spec
        for key, spec in _contract(kind, name, path).items()
        if key not in _STUDY_OWNED[kind]
    }


def _validate_study_selection(value: Any, kind: str, path: str, depth: int) -> None:
    obj = _object(value, path)
    _exact_keys(obj, {"type"}, {"type", "params"}, path)
    name = obj["type"]
    if type(name) is not str:
        _fail(path, "type must be a string")
    contract = _study_contract(kind, name, path)
    params = _object(obj.get("params", {}), f"{path}.params")
    required = {key for key, spec in contract.items() if spec.required}
    _exact_keys(params, required, set(contract), f"{path}.params")
    for key, param in params.items():
        _validate_parameter(param, contract[key], f"{path}.params.{key}", depth)


def _validate_named_space(value: Any, path: str) -> None:
    obj = _object(value, path)
    if not obj:
        _fail(path, "search space must not be empty")
    for name, definition in obj.items():
        location = f"{path}.{name}"
        if not name.strip():
            _fail(location, "parameter name must not be empty")
        if type(definition) is list:
            if len(definition) != 2 or not all(map(_finite_number, definition)):
                _fail(location, "expected two finite bounds")
        else:
            spec = _object(definition, location)
            kind = spec.get("type")
            if kind == "categorical":
                _exact_keys(spec, {"type", "values"}, {"type", "values"}, location)
                values = spec["values"]
                if type(values) is not list or not all(map(_finite_number, values)):
                    _fail(location, "expected numeric category values")
            elif kind in ("continuous", "integer"):
                keys = {"type", "lower", "upper"}
                _exact_keys(spec, keys, keys, location)
                for key in ("lower", "upper"):
                    if kind == "integer":
                        if type(spec[key]) is not int:
                            _fail(location, "integer bounds must be integers")
                    elif not _finite_number(spec[key]):
                        _fail(location, "expected finite bounds")
            else:
                _fail(location, "unknown variable type")


def _named_space_schema() -> dict[str, Any]:
    pair = {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}
    choices = [pair]
    for kind in ("continuous", "integer"):
        number = {"type": "integer" if kind == "integer" else "number"}
        choices.append(
            {
                "type": "object",
                "properties": {"type": {"const": kind}, "lower": number, "upper": number},
                "required": ["type", "lower", "upper"],
                "additionalProperties": False,
            }
        )
    choices.append(
        {
            "type": "object",
            "properties": {
                "type": {"const": "categorical"},
                "values": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["type", "values"],
            "additionalProperties": False,
        }
    )
    return {"type": "object", "minProperties": 1, "additionalProperties": {"oneOf": choices}}


def _study_selection_schema(kind: str) -> dict[str, Any]:
    choices = []
    for name in _STUDY_NAMES[kind]:
        contract = _study_contract(kind, name, "$")
        required = sorted(key for key, spec in contract.items() if spec.required)
        properties = {key: _parameter_schema(spec) for key, spec in contract.items()}
        choices.append(
            {
                "type": "object",
                "properties": {
                    "type": {"const": name},
                    "params": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": False,
                    },
                },
                "required": ["type", "params"] if required else ["type"],
                "additionalProperties": False,
            }
        )
    return {"oneOf": choices}


def _validate_named_map(value: Any, kind: str, path: str) -> None:
    for key, item in _object(value, path).items():
        if not key.strip():
            _fail(path, "names must be nonempty")
        if kind == "parent_map":
            if type(item) is not list or any(type(v) is not str or not v.strip() for v in item):
                _fail(f"{path}.{key}", "expected an array of parent names")
        elif not _finite_number(item):
            _fail(f"{path}.{key}", "expected a finite number")


def _validate_dimension_map(value: Any, kind: str, path: str) -> None:
    for key, item in _object(value, path).items():
        if not key.isascii() or not key.isdecimal() or (len(key) > 1 and key[0] == "0"):
            _fail(path, "dimension keys must be canonical nonnegative integer strings")
        if kind == "categorical_map":
            if type(item) is not list or not item or not all(map(_finite_number, item)):
                _fail(f"{path}.{key}", "expected a nonempty finite numeric array")
        elif not _finite_number(item):
            _fail(f"{path}.{key}", "expected a finite number")


def _valid_index(value: Any) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _validate_linear_constraints(value: Any, path: str) -> None:
    if type(value) is not list:
        _fail(path, "expected a linear constraint array")
    for index, item in enumerate(value):
        location = f"{path}[{index}]"
        obj = _object(item, location)
        keys = {"indices", "coefficients", "rhs"}
        _exact_keys(obj, keys, keys, location)
        indices, coefficients = obj["indices"], obj["coefficients"]
        if type(indices) is dict and type(coefficients) is dict:
            _reference(indices, f"{location}.indices")
            _reference(coefficients, f"{location}.coefficients")
        else:
            if type(indices) is not list or type(coefficients) is not list:
                _fail(location, "use two literal arrays or two runtime references")
            if not indices or not coefficients or len(indices) != len(coefficients):
                _fail(location, "indices and coefficients must have equal nonzero lengths")
            if not all(map(_finite_number, coefficients)):
                _fail(location, "coefficients must be finite numbers")
            if not (
                all(_valid_index(i) for i in indices)
                or all(
                    type(pair) is list and len(pair) == 2 and all(_valid_index(i) for i in pair)
                    for pair in indices
                )
            ):
                _fail(location, "indices must be nonnegative integers or pairs of integers")
        if not _finite_number(obj["rhs"]):
            _fail(location, "rhs must be a finite number")


def validate_config(config: Any) -> dict[str, Any]:
    """Validate structure and supported parameter types; return a detached copy.

    Literal rectangularity is checked here; runtime references and scientific
    tensor shape requirements are checked during construction.
    No scientific computation or component construction is performed here.
    """
    _validate(config, "$", 0)
    return json.loads(json.dumps(config, allow_nan=False))


def _reference_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"$ref": {"type": "string", "pattern": r"\S"}},
        "required": ["$ref"],
        "additionalProperties": False,
    }


def _schema(kind: str, name: str) -> dict[str, Any]:
    contract = _contract(kind, name, "$")
    properties = {key: _parameter_schema(spec) for key, spec in contract.items()}
    return {
        "type": "object",
        "properties": {
            "version": {"type": "integer", "const": 1},
            "kind": {"const": kind},
            "type": {"const": name},
            "params": {
                "type": "object",
                "properties": properties,
                "required": sorted(key for key, spec in contract.items() if spec.required),
                "additionalProperties": False,
            },
        },
        "required": ["version", "kind", "type", "params"],
        "additionalProperties": False,
    }


def _definition_key(kind: str, name: str) -> str:
    return f"{kind}.{name}"


def _constraint_indices_schema() -> dict[str, Any]:
    index = {"type": "integer", "minimum": 0, "maximum": 2**63 - 1}
    pair = {"type": "array", "minItems": 2, "maxItems": 2, "items": index}
    return {
        "type": "array",
        "minItems": 1,
        "oneOf": [{"items": index}, {"items": pair}],
    }


def _tensor_array_schema(spec: _Parameter) -> dict[str, Any]:
    key = "integer_tensor_array" if spec.integer_tensor else "numeric_tensor_array"
    return {"$ref": f"#/$defs/{key}"}


def _parameter_schema(spec: _Parameter) -> dict[str, Any]:
    if spec.kind == "reference":
        schema = _reference_schema()
    elif spec.kind == "outcome_bounds":
        schema = {
            "type": "object",
            "minProperties": 1,
            "propertyNames": {"pattern": "^(0|[1-9][0-9]*)$"},
            "additionalProperties": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": ["number", "null"]},
            },
        }
    elif spec.kind == "tensor_map":
        schema = {
            "type": "object",
            "minProperties": 1,
            "propertyNames": {"pattern": "^(0|[1-9][0-9]*)$"},
            "additionalProperties": _parameter_schema(_TENSOR),
        }
    elif spec.kind == "causal_node_array":
        schema = {"type": "array", "minItems": 1, "items": {"type": "string", "pattern": r"\S"}}
    elif spec.kind == "temporal_family_array":
        schema = {
            "type": "array",
            "minItems": 1,
            "items": {"enum": ["regression", "binary", "multiclass", "ordinal"]},
        }
    elif spec.kind == "nullable_integer_array":
        schema = {
            "type": "array",
            "minItems": 1,
            "items": {"type": ["integer", "null"]},
        }
    elif spec.kind == "nullable_string_array":
        schema = {
            "type": "array",
            "items": {
                "anyOf": [{"type": "string", "pattern": r"\S"}, {"type": "null"}],
            },
        }
    elif spec.kind == "nullable_number_array":
        schema = {
            "type": "array",
            "minItems": 1,
            "items": {"type": ["number", "null"]},
        }
    elif spec.kind == "callable_map":
        schema = {"type": "object", "additionalProperties": _reference_schema()}
    elif spec.kind == "nullable_callable_array":
        schema = {
            "type": "array",
            "minItems": 1,
            "items": {"anyOf": [_reference_schema(), {"type": "null"}]},
        }
    elif spec.kind == "reference_array":
        schema = {"type": "array", "minItems": 1, "items": _reference_schema()}
    elif spec.kind == "callable_array":
        schema = {"type": "array", "items": _reference_schema()}
    elif spec.kind == "boolean_tensor":
        schema = {
            "oneOf": [
                _reference_schema(),
                {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "boolean"},
                    },
                },
            ]
        }
    elif spec.kind == "integer_or_string":
        schema = {"oneOf": [{"type": "integer"}, {"type": "string", "pattern": r"\S"}]}
    elif spec.kind == "constraint_direction":
        schema = {"enum": ["less_than_or_equal", "greater_than_or_equal"]}
    elif spec.kind == "tensor":
        schema = {"oneOf": [_reference_schema(), _tensor_array_schema(spec)]}
    elif spec.kind == "number_or_tensor":
        schema = {"oneOf": [{"type": "number"}, _reference_schema(), _tensor_array_schema(spec)]}
    elif spec.kind in ("parent_map", "named_numbers"):
        values = {"type": "number"}
        if spec.kind == "parent_map":
            values = {"type": "array", "items": {"type": "string", "minLength": 1}}
        schema = {"type": "object", "additionalProperties": values}
    elif spec.kind == "option_map":
        schema = {"$ref": "#/$defs/optimizer_option_map"}
    elif spec.kind == "named_space":
        schema = _named_space_schema()
    elif spec.kind == "study_selection":
        schema = _study_selection_schema(spec.component_kind)
    elif spec.kind == "number_array":
        schema = {"type": "array", "items": {"type": "number"}}
    elif spec.kind in (
        "component",
        "component_array",
        "model_or_callable",
        "distribution_or_tensor",
    ):
        choices = [_reference_schema()]
        if spec.kind == "distribution_or_tensor":
            choices.append(_tensor_array_schema(spec))
        choices.extend(
            {"$ref": f"#/$defs/{_definition_key(spec.component_kind, name)}"}
            for name in list_configurable_components(spec.component_kind)
        )
        schema = {"oneOf": choices}
        if spec.kind == "component_array":
            schema = {"type": "array", "minItems": 1, "items": schema}
    elif spec.kind == "hierarchy_map":
        schema = {
            "type": "object",
            "propertyNames": {"pattern": "^(0|[1-9][0-9]*)$"},
            "additionalProperties": {
                "type": "object",
                "additionalProperties": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                },
            },
        }
    elif spec.kind in ("index_map", "index_lists", "tensor_list"):
        row_schema = {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
        }
        if spec.kind == "tensor_list":
            row_schema = _parameter_schema(_TENSOR)
        if spec.kind == "index_map":
            schema = {"type": "object", "additionalProperties": row_schema}
        else:
            schema = {"type": "array", "minItems": 1, "items": row_schema}
    elif spec.kind == "feature_map_array":
        schema = {
            "type": "array",
            "minItems": 1,
            "items": _parameter_schema(_Parameter("feature_map")),
        }
    elif spec.kind in ("categorical_map", "feature_map"):
        values = {"type": "number"}
        if spec.kind == "categorical_map":
            values = {"type": "array", "minItems": 1, "items": values}
        schema = {
            "type": "object",
            "propertyNames": {"pattern": "^(0|[1-9][0-9]*)$"},
            "additionalProperties": values,
        }
    elif spec.kind == "nonlinear_constraints":
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "function": _reference_schema(),
                    "is_intrapoint": {"type": "boolean"},
                },
                "required": ["function", "is_intrapoint"],
                "additionalProperties": False,
            },
        }
    elif spec.kind == "linear_constraints":
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "indices": {
                        "oneOf": [
                            _reference_schema(),
                            _constraint_indices_schema(),
                        ]
                    },
                    "coefficients": {
                        "oneOf": [
                            _reference_schema(),
                            {"type": "array", "minItems": 1, "items": {"type": "number"}},
                        ]
                    },
                    "rhs": {"type": "number"},
                },
                "required": ["indices", "coefficients", "rhs"],
                "additionalProperties": False,
                "oneOf": [
                    {
                        "properties": {
                            "indices": {"type": "array"},
                            "coefficients": {"type": "array"},
                        }
                    },
                    {
                        "properties": {
                            "indices": {"type": "object"},
                            "coefficients": {"type": "object"},
                        }
                    },
                ],
            },
        }
    elif spec.kind == "string":
        schema = {"type": "string", "pattern": r"\S"}
        if spec.choices:
            schema["enum"] = list(spec.choices)
    elif spec.kind == "integer_array":
        schema = {"type": "array", "items": {"type": "integer"}}
    elif spec.kind == "integer_or_tensor":
        schema = {"oneOf": [{"type": "integer"}, _reference_schema(), _tensor_array_schema(spec)]}
    else:
        schema = {"type": spec.kind}
    if spec.nullable:
        return {"anyOf": [schema, {"type": "null"}]}
    return schema


def configuration_schema(kind: str, name: str, /) -> dict[str, Any]:
    """Export a JSON Schema including recursive definitions for nested components."""
    _contract(kind, name, "$")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **_schema(kind, name),
        "$defs": {
            **{
                _definition_key(category, component): _schema(category, component)
                for category, component in sorted(_CONTRACTS)
            },
            "optimizer_option_map": {
                "type": "object",
                "additionalProperties": {
                    "anyOf": [
                        {"type": ["string", "boolean", "number", "null"]},
                        {"$ref": "#/$defs/optimizer_option_map"},
                    ]
                },
            },
            "numeric_tensor_array": {
                "type": "array",
                "items": {"anyOf": [{"type": "number"}, {"$ref": "#/$defs/numeric_tensor_array"}]},
            },
            "integer_tensor_array": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "integer", "minimum": -(2**63), "maximum": 2**63 - 1},
                        {"$ref": "#/$defs/integer_tensor_array"},
                    ]
                },
            },
        },
    }


def _resolve_reference(
    value: Any, spec: _Parameter, references: Mapping[str, Any], path: str
) -> Any:
    name = _reference(value, path)
    if name not in references:
        _fail(path, f"missing runtime reference {name!r}")
    result = references[name]
    if spec.runtime_type == "tensor":
        from torch import Tensor

        if not isinstance(result, Tensor):
            _fail(path, "runtime reference must be a Tensor")
    elif spec.runtime_type in (
        "functional_data",
        "functional_input",
        "functional_inputs",
        "functional_basis",
    ):
        from torch import Tensor

        from robotorchan.functional.basis import FunctionalBasis
        from robotorchan.functional.data import FunctionalData

        if spec.runtime_type == "functional_basis":
            valid = isinstance(result, FunctionalBasis)
        elif spec.runtime_type == "functional_data" and isinstance(result, (list, tuple)):
            valid = bool(result) and all(isinstance(block, FunctionalData) for block in result)
        else:
            valid = isinstance(result, FunctionalData) or (
                spec.runtime_type == "functional_inputs" and isinstance(result, Tensor)
            )
        if not valid:
            _fail(path, f"Expected a {spec.runtime_type} runtime reference.")
    elif spec.runtime_type in (
        "inverse_problem",
        "inverse_posterior",
        "inverse_transform",
        "inverse_noise",
    ):
        from torch import Tensor
        from torch.distributions import Distribution, Transform

        from robotorchan.inverse.dynamic import StateSpaceNoise
        from robotorchan.inverse.posterior import InversePosterior
        from robotorchan.inverse.problem import InverseProblem

        expected = {
            "inverse_problem": InverseProblem,
            "inverse_posterior": InversePosterior,
            "inverse_transform": Transform,
            "inverse_noise": (Distribution, Tensor, StateSpaceNoise),
        }[spec.runtime_type]
        if not isinstance(result, expected):
            _fail(path, f"invalid {spec.runtime_type} runtime reference")
    elif spec.runtime_type == "callable":
        if not callable(result):
            _fail(path, "runtime reference must be callable")
    elif spec.runtime_type == "model_or_callable":
        from botorch.models.model import Model

        if not isinstance(result, Model) and not callable(result):
            _fail(path, "runtime reference must be a Model or callable")
    elif spec.runtime_type in ("distribution", "distribution_or_tensor"):
        from torch import Tensor
        from torch.distributions import Distribution

        expected = (
            (Distribution, Tensor)
            if spec.runtime_type == "distribution_or_tensor"
            else Distribution
        )
        if not isinstance(result, expected):
            _fail(path, "runtime reference must match the declared distribution or tensor type")
    elif spec.runtime_type in ("input_reducer", "output_reducer", "probability_calibrator"):
        from robotorchan.models.classification.calibration.base import ProbabilityCalibrator
        from robotorchan.reduction.base import InputReducer, OutputReducer

        reducer_types = {
            "input_reducer": InputReducer,
            "output_reducer": OutputReducer,
            "probability_calibrator": ProbabilityCalibrator,
        }
        native_type = reducer_types[spec.runtime_type]
        if not isinstance(result, native_type):
            _fail(path, f"runtime reference must be a {native_type.__name__}")
    elif spec.runtime_type == "causal_observation":
        from robotorchan.causal.data import CausalObservation

        if not isinstance(result, CausalObservation):
            _fail(path, "runtime reference must be a CausalObservation")
    elif spec.runtime_type == "pairwise_likelihood":
        from botorch.models.likelihoods.pairwise import PairwiseLikelihood

        if not isinstance(result, PairwiseLikelihood):
            _fail(path, "runtime reference must be a PairwiseLikelihood")
    elif spec.runtime_type == "model_list":
        from botorch.models.model import ModelList

        if not isinstance(result, ModelList):
            _fail(path, "runtime reference must be a ModelList")
    elif spec.runtime_type in ("classification_pof", "model_list_gp"):
        from botorch.models.model_list_gp_regression import ModelListGP

        from robotorchan.semantics.probability import ClassificationProbabilityOfFeasibility

        native_type = (
            ClassificationProbabilityOfFeasibility
            if spec.runtime_type == "classification_pof"
            else ModelListGP
        )
        if not isinstance(result, native_type):
            _fail(path, f"runtime reference must be a {native_type.__name__}")
    elif spec.runtime_type in ("gaussian_calibration", "multivariate_normal", "torch_module"):
        from torch.distributions import MultivariateNormal
        from torch.nn import Module

        from robotorchan.physics.calibration import GaussianCalibration

        native_types = {
            "gaussian_calibration": GaussianCalibration,
            "multivariate_normal": MultivariateNormal,
            "torch_module": Module,
        }
        native_type = native_types[spec.runtime_type]
        if not isinstance(result, native_type):
            _fail(path, f"runtime reference must be a {native_type.__name__}")
    elif spec.runtime_type in (
        "temporal_history",
        "list_sampler",
        "decoupled_epig",
        "decoupled_kg",
        "decoupled_particle_kg",
        "heterogeneous_model",
    ):
        from botorch.sampling.list_sampler import ListSampler

        from robotorchan.acquisition.decoupled import (
            qDecoupledExpectedPredictiveInformationGain,
            qDecoupledKnowledgeGradient,
            qDecoupledParticleKnowledgeGradient,
        )
        from robotorchan.models.heterogeneous import HeterogeneousModel
        from robotorchan.temporal.decoupled_history import TemporalEvaluationHistory

        native_types = {
            "temporal_history": TemporalEvaluationHistory,
            "list_sampler": ListSampler,
            "decoupled_epig": qDecoupledExpectedPredictiveInformationGain,
            "decoupled_kg": qDecoupledKnowledgeGradient,
            "decoupled_particle_kg": qDecoupledParticleKnowledgeGradient,
            "heterogeneous_model": HeterogeneousModel,
        }
        native_type = native_types[spec.runtime_type]
        if not isinstance(result, native_type):
            _fail(path, f"runtime reference must be a {native_type.__name__}")
    elif spec.runtime_type is not None:
        from botorch.acquisition.acquisition import AcquisitionFunction
        from botorch.acquisition.cost_aware import CostAwareUtility
        from botorch.acquisition.multi_objective.objective import MCMultiOutputObjective
        from botorch.acquisition.objective import MCAcquisitionObjective, PosteriorTransform
        from botorch.models.deterministic import DeterministicModel
        from botorch.models.model import Model
        from botorch.models.transforms.input import InputTransform
        from botorch.models.transforms.outcome import OutcomeTransform
        from botorch.sampling.base import MCSampler
        from botorch.utils.multi_objective.box_decompositions.non_dominated import (
            FastNondominatedPartitioning,
        )
        from gpytorch.kernels import Kernel
        from gpytorch.likelihoods import Likelihood
        from gpytorch.means import Mean
        from gpytorch.priors import Prior

        from robotorchan.causal.graph import CausalGraph
        from robotorchan.models.standard.variational import SingleTaskVariationalGP
        from robotorchan.optim.constraints.contracts import CandidateConstraints
        from robotorchan.optim.domains.variable_space import MixedVariableSpace
        from robotorchan.optim.embedding.baxus import BAxUSState
        from robotorchan.optim.latent.reconstruction import LatentReconstruction
        from robotorchan.optim.trust_region.discrete import DiscreteTrustRegionState
        from robotorchan.optim.trust_region.dynamic_multi import DynamicMultiRegionState
        from robotorchan.optim.trust_region.turbo import TuRBOState
        from robotorchan.physics.coordinates import AffinePhysicsCoordinates
        from robotorchan.semantics.constraints import ContinuousConstraint
        from robotorchan.study.search_space import SearchSpace
        from robotorchan.workflow.cost_budget import CostBudget

        types = {
            "model": Model,
            "deterministic_model": DeterministicModel,
            "streaming_base_model": SingleTaskVariationalGP,
            "cost_model": Model,
            "cost_utility": CostAwareUtility,
            "coordinates": AffinePhysicsCoordinates,
            "causal_graph": CausalGraph,
            "state": TuRBOState,
            "dynamic_region_state": DynamicMultiRegionState,
            "baxus_state": BAxUSState,
            "latent_reconstruction": LatentReconstruction,
            "discrete_state": DiscreteTrustRegionState,
            "budget": CostBudget,
            "outcome_constraint": ContinuousConstraint,
            "search_space": SearchSpace,
            "acquisition": AcquisitionFunction,
            "sampler": MCSampler,
            "partitioning": FastNondominatedPartitioning,
            "objective": MCAcquisitionObjective,
            "multi_output_objective": MCMultiOutputObjective,
            "posterior_transform": PosteriorTransform,
            "constraint": CandidateConstraints,
            "variable_space": MixedVariableSpace,
            "kernel": Kernel,
            "mean": Mean,
            "likelihood": Likelihood,
            "prior": Prior,
            "input_transform": InputTransform,
            "outcome_transform": OutcomeTransform,
        }
        expected = types[spec.runtime_type]
        if not isinstance(result, expected):
            label = "BoTorch Model" if spec.runtime_type == "model" else expected.__name__
            _fail(path, f"runtime reference must be a {label}")
    return result


def _build(
    config: dict[str, Any], references: Mapping[str, Any], path: str, *, initial_trials: tuple = ()
) -> Any:
    kind, name = config["kind"], config["type"]
    contract = _contract(kind, name, path)
    params = {
        key: _resolve_parameter(value, contract[key], references, f"{path}.params.{key}")
        for key, value in config["params"].items()
    }
    if kind == "acquisition" and name in (
        "TemporalRobustAcquisition",
        "TemporalBinaryRobustAcquisition",
    ):
        params["dimensions"] = tuple(params["dimensions"])
    if kind == "acquisition" and name in (
        "ForecastAwareAcquisition",
        "ForecastLogEI",
        "ForecastLogEHVI",
    ):
        params["context_indices"] = tuple(params["context_indices"])
    if (
        kind == "acquisition"
        and name == "qDecoupledKnowledgeGradient"
        and "constraint_indices" in params
    ):
        params["constraint_indices"] = tuple(params["constraint_indices"])
    if kind == "model" and name in ("TemporalDecoupledModel", "TemporalHeterogeneousModel"):
        for key in ("fidelity_dims", "cat_dims"):
            if key in params:
                params[key] = tuple(params[key])
    # Resolve only fixed categories and names validated against explicit
    # contracts. Never import a module path supplied by the configuration.
    if kind == "study":
        return _build_study(params, initial_trials=initial_trials)
    if kind == "model":
        from robotorchan.models.factory import get_model_constructor

        constructor = get_model_constructor(name)
    elif kind == "acquisition":
        constructor = _scientific_constructor(kind, name)
        if constructor is None:
            from robotorchan.acquisition.factory import get_acquisition_constructor

            constructor = get_acquisition_constructor(name)
    elif kind == "optimizer":
        from robotorchan.optim.factory import create_optimizer

        return create_optimizer(name, **params)
    elif kind == "model_proposal":
        from robotorchan.optim.factory import create_model_proposal

        if name == "propose_dynamic_multi_region":
            for key in ("context_indices", "previous_generations"):
                if key in params:
                    params[key] = tuple(params[key])
        return create_model_proposal(name, **params)
    elif kind == "search_strategy":
        from robotorchan.optim.search_factory import resolve_search_strategy

        constructor = resolve_search_strategy(name)
    else:
        constructor = _scientific_constructor(kind, name)
        if constructor is None:
            constructor = _native_constructor(kind, name)
    if kind == "analysis":
        from functools import partial

        return partial(constructor, **params)
    if kind == "distribution":
        # Distribution scalar parameters use the same deterministic dtype as arrays.
        from torch import double, tensor

        params = {
            key: tensor(value, dtype=double, device="cpu")
            if type(value) in (int, float) and key != "reinterpreted_batch_ndims"
            else value
            for key, value in params.items()
        }
    if kind == "model" and name in ("ModelListGP", "ClassificationModelList", "HeterogeneousModel"):
        return constructor(*params.pop("models"), **params)
    if kind == "model" and name in (
        "GPBinaryClassificationEnsemble",
        "HeterogeneousBinaryClassificationEnsemble",
        "MulticlassClassificationEnsemble",
        "OrdinalClassificationEnsemble",
    ):
        return constructor(*params.pop("members"), **params)
    if kind == "kernel" and name in ("AdditiveKernel", "ProductKernel"):
        return constructor(*params["kernels"])
    if kind == "sampler":
        from torch import Size

        params["sample_shape"] = Size(params["sample_shape"])
    if kind == "dynamic_region_state":
        params["regions"] = tuple(params["regions"])
        params["restart_lengths"] = tuple(params["restart_lengths"])
    return constructor(**params)


def _resolve_parameter(
    value: Any, spec: _Parameter, references: Mapping[str, Any], path: str
) -> Any:
    if value is None:
        return None
    if spec.kind == "study_selection":
        contract = _study_contract(spec.component_kind, value["type"], path)
        return (
            value["type"],
            {
                key: _resolve_parameter(item, contract[key], references, f"{path}.params.{key}")
                for key, item in value.get("params", {}).items()
            },
        )
    if spec.kind == "named_space":
        return _resolve_named_space(value)
    if spec.kind == "outcome_bounds":
        return {int(key): tuple(bounds) for key, bounds in value.items()}
    if spec.kind == "tensor_map":
        return {
            int(key): _resolve_parameter(item, _TENSOR, references, f"{path}.{key}")
            for key, item in value.items()
        }
    if spec.kind == "tensor_list":
        return [
            _resolve_parameter(row, _TENSOR, references, f"{path}[{index}]")
            for index, row in enumerate(value)
        ]
    if spec.kind == "hierarchy_map":
        return {
            int(parent): {float(level): children for level, children in branches.items()}
            for parent, branches in value.items()
        }
    if spec.kind == "feature_map_array":
        return [{int(key): item for key, item in row.items()} for row in value]
    if spec.kind in ("categorical_map", "feature_map"):
        return {int(key): item for key, item in value.items()}
    if spec.kind == "nonlinear_constraints":
        return tuple(
            (
                _resolve_reference(
                    item["function"], _CALLABLE, references, f"{path}[{i}].function"
                ),
                item["is_intrapoint"],
            )
            for i, item in enumerate(value)
        )
    if spec.kind == "linear_constraints":
        return tuple(
            _resolve_linear_constraint(item, references, f"{path}[{i}]")
            for i, item in enumerate(value)
        )
    if spec.kind == "component_array":
        item_spec = _Parameter(
            "component",
            runtime_type=spec.runtime_type or spec.component_kind,
            component_kind=spec.component_kind,
        )
        return [
            _resolve_parameter(item, item_spec, references, f"{path}[{i}]")
            for i, item in enumerate(value)
        ]
    if spec.kind == "causal_node_array":
        return value
    if spec.kind in ("nullable_string_array", "temporal_family_array", "nullable_integer_array"):
        return value
    if spec.kind == "distribution_or_tensor" and type(value) is list:
        return _literal_tensor(value)
    if spec.kind in ("component", "model_or_callable", "distribution_or_tensor"):
        if "$ref" not in value:
            return _build(value, references, path)
        return _resolve_reference(value, spec, references, path)
    if spec.kind == "callable_map":
        return {
            key: _resolve_reference(item, _CALLABLE, references, f"{path}.{key}")
            for key, item in value.items()
        }
    if spec.kind == "nullable_callable_array":
        return [
            None
            if item is None
            else _resolve_reference(item, _CALLABLE, references, f"{path}[{i}]")
            for i, item in enumerate(value)
        ]
    if spec.kind == "reference_array":
        return [
            _resolve_reference(item, spec, references, f"{path}[{i}]")
            for i, item in enumerate(value)
        ]
    if spec.kind == "callable_array":
        return [
            _resolve_reference(item, _CALLABLE, references, f"{path}[{i}]")
            for i, item in enumerate(value)
        ]
    if spec.kind == "boolean_tensor":
        import torch

        if type(value) is dict:
            result = _resolve_reference(value, spec, references, path)
            if result.dtype != torch.bool:
                _fail(path, "runtime reference must be a boolean tensor")
            return result
        return torch.tensor(value, dtype=torch.bool)
    if spec.kind == "constraint_direction":
        from robotorchan.semantics.direction import ConstraintDirection

        return ConstraintDirection(value)
    if spec.kind == "reference":
        return _resolve_reference(value, spec, references, path)
    if spec.kind in ("tensor", "integer_or_tensor", "number_or_tensor"):
        if type(value) is dict:
            return _resolve_reference(value, spec, references, path)
        if type(value) is list:
            return _literal_tensor(value, integer=spec.integer_tensor)
    return value


def _literal_tensor(value: list, *, integer: bool = False) -> Any:
    import torch

    return torch.tensor(value, dtype=torch.long if integer else torch.double, device="cpu")


def _resolve_linear_constraint(
    item: dict[str, Any], references: Mapping[str, Any], path: str
) -> tuple[Any, Any, float]:
    if type(item["indices"]) is dict:
        indices = _resolve_reference(item["indices"], _TENSOR, references, f"{path}.indices")
        coefficients = _resolve_reference(
            item["coefficients"], _TENSOR, references, f"{path}.coefficients"
        )
    else:
        # Literal constants have a deterministic representation, independent
        # of torch's global default dtype/device. Native backends align them
        # to the candidate tensor when evaluating constraints.
        indices = _literal_tensor(item["indices"], integer=True)
        coefficients = _literal_tensor(item["coefficients"])
    return indices, coefficients, item["rhs"]


# Fixed source modules for scientific entry points absent from the generic
# factories. User-supplied module paths are never used.
_SCIENTIFIC_MODULES = {
    ("functional_study", "FunctionalStudy"): "robotorchan.workflow.functional",
    **{
        ("input_reducer", name): "robotorchan.reduction.input"
        for name in ("PCAInputReducer", "PLSInputReducer", "RandomProjectionInputReducer")
    },
    **{
        ("output_reducer", name): "robotorchan.reduction.output"
        for name in ("OutputPCAReducer", "OutputPLSReducer")
    },
    **{
        ("multi_output_objective", name): "botorch.acquisition.multi_objective.objective"
        for name in (
            "IdentityMCMultiOutputObjective",
            "WeightedMCMultiOutputObjective",
            "GenericMCMultiOutputObjective",
        )
    },
    ("kernel", "ModulatedResidualKernel"): "robotorchan.physics.discrepancy",
    ("kernel", "PhysicalCovarianceKernel"): "robotorchan.physics.discrepancy",
    ("objective", "CurveObjective"): "robotorchan.objectives.functional",
    ("kernel", "FunctionalKernel"): "robotorchan.functional.kernel",
    ("kernel", "PhysicalAnisotropicKernel"): "robotorchan.physics.anisotropic",
    ("kernel", "GreenFunctionKernel"): "robotorchan.physics.green",
    ("kernel", "CurlFreeRBFKernel"): "robotorchan.physics.vector_kernels",
    ("kernel", "DivergenceFreeRBFKernel"): "robotorchan.physics.vector_kernels",
    ("dynamic_region_state", "DynamicMultiRegionState"): (
        "robotorchan.optim.trust_region.dynamic_multi"
    ),
    ("baxus_state", "BAxUSState"): "robotorchan.optim.embedding.baxus",
    ("cost_model", "AffineFidelityCostModel"): "botorch.models.cost",
    ("cost_utility", "InverseCostWeightedUtility"): "botorch.acquisition.cost_aware",
    ("acquisition", "qBayesianInformationGain"): (
        "robotorchan.acquisition.active_learning.bayesian_information"
    ),
    **{
        ("acquisition", name): "robotorchan.uq.active_learning"
        for name in ("FunctionalVarianceReduction",)
    },
    **{
        ("analysis", name): "robotorchan.acquisition.active_learning.parameter_design"
        for name in (
            "gaussian_parameter_information_gain",
            "gaussian_parameter_posterior_covariance",
        )
    },
    ("partitioning", "FastNondominatedPartitioning"): (
        "botorch.utils.multi_objective.box_decompositions.non_dominated"
    ),
    ("multi_region_state", "TuRBOMultiRegionState"): "robotorchan.optim.trust_region.turbo_multi",
    ("budget", "CostBudget"): "robotorchan.workflow.cost_budget",
    ("outcome_constraint", "ContinuousConstraint"): "robotorchan.semantics.constraints",
    ("discrete_state", "DiscreteTrustRegionState"): "robotorchan.optim.trust_region.discrete",
    ("analysis", "rgpe_weights"): "robotorchan.optim.transfer.rgpe",
    ("analysis", "select_warm_start_points"): "robotorchan.optim.transfer.warm_start",
    ("state", "TuRBOState"): "robotorchan.optim.trust_region.turbo",
    ("analysis", "quadrature_propagate"): "robotorchan.uq.quadrature",
    ("analysis", "polynomial_chaos"): "robotorchan.uq.polynomial_chaos",
    ("analysis", "shapley_effects"): "robotorchan.sensitivity.shapley",
    ("analysis", "gaussian_mixture_information_gain"): (
        "robotorchan.acquisition.active_learning.particle_information"
    ),
    ("analysis", "ensemble_assimilation"): "robotorchan.physics.data_assimilation.ensemble",
    ("causal_model", "StructuralCausalModel"): "robotorchan.causal.scm",
    ("analysis", "propagate_uncertainty"): "robotorchan.uq.propagation",
    ("analysis", "threshold_probability"): "robotorchan.uq.reliability",
    ("analysis", "sobol_indices"): "robotorchan.sensitivity.sobol",
    ("analysis", "morris_indices"): "robotorchan.sensitivity.morris",
    ("analysis", "local_sensitivity"): "robotorchan.sensitivity.local",
    ("inverse_forward", "LinearObservation"): "robotorchan.inverse.problem",
    ("inverse_forward", "BoTorchForward"): "robotorchan.inverse.surrogate",
    ("inverse_problem", "InverseProblem"): "robotorchan.inverse.problem",
    ("inverse_posterior", "InversePosterior"): "robotorchan.inverse.posterior",
    ("analysis", "fit_inverse_least_squares"): "robotorchan.inverse.optimization",
    ("analysis", "fit_inverse_map"): "robotorchan.inverse.optimization",
    ("analysis", "inverse_identifiability"): "robotorchan.inverse.identifiability",
    ("analysis", "evaluate_surrogate"): "robotorchan.inverse.surrogate",
    ("analysis", "sample_inverse_smc"): "robotorchan.inverse.smc",
    ("analysis", "sample_inverse_pyro"): "robotorchan.inverse.sampling",
    ("analysis", "inverse_chain_diagnostics"): "robotorchan.inverse.sampling",
    ("analysis", "sample_rejection_abc"): "robotorchan.inverse.likelihood_free",
    ("analysis", "gaussian_synthetic_log_likelihood"): "robotorchan.inverse.likelihood_free",
    ("analysis", "fit_inverse_sbi"): "robotorchan.inverse.neural",
    ("analysis", "fit_calibration_map"): "robotorchan.physics.calibration",
    ("analysis", "rolling_temperature_calibration"): (
        "robotorchan.temporal.classification.calibration"
    ),
    ("analysis", "autoregressive_features"): "robotorchan.temporal.autoregression",
    ("coordinates", "AffinePhysicsCoordinates"): "robotorchan.physics.coordinates",
    ("mean", "PhysicsMean"): "robotorchan.physics.means",
    **{
        ("kernel", name): "robotorchan.physics.kernels"
        for name in ("PhysicalFeatureKernel", "FiniteGroupInvariantKernel", "PhysicalGibbsKernel")
    },
    ("kernel", "make_temporal_kernel"): "robotorchan.temporal.kernels",
    ("causal_graph", "CausalGraph"): "robotorchan.causal.graph",
    ("problem", "ProblemSpec"): "robotorchan.workflow.problem",
    ("search_space", "SearchSpace"): "robotorchan.study.search_space",
    ("intervention", "HardIntervention"): "robotorchan.causal.intervention",
    **{
        ("distribution", name): "torch.distributions"
        for name in ("Normal", "Uniform", "MultivariateNormal", "Independent")
    },
}


def _scientific_constructor(kind: str, name: str) -> Any:
    from importlib import import_module

    module = _SCIENTIFIC_MODULES.get((kind, name))
    return None if module is None else getattr(import_module(module), name)


def _native_constructor(kind: str, name: str) -> Any:
    # Static namespaces, not module paths from user input. The contract
    # allowlist has already checked both identifiers.
    from botorch.acquisition import objective
    from botorch.models.transforms import input as input_transforms
    from botorch.models.transforms import outcome as outcome_transforms
    from botorch.sampling import normal
    from gpytorch import kernels, likelihoods, means, priors

    from robotorchan.optim.constraints.contracts import CandidateConstraints
    from robotorchan.optim.domains.variable_space import MixedVariableSpace

    if kind == "constraint":
        return CandidateConstraints
    if kind == "variable_space":
        return MixedVariableSpace

    namespaces = {
        "sampler": normal,
        "objective": objective,
        "posterior_transform": objective,
        "kernel": kernels,
        "mean": means,
        "likelihood": likelihoods,
        "prior": priors,
        "input_transform": input_transforms,
        "outcome_transform": outcome_transforms,
    }
    return getattr(namespaces[kind], name)


def _resolve_named_space(value: dict[str, Any]) -> dict[str, Any]:
    from robotorchan.study.search_space import Categorical, Continuous, Integer

    result = {}
    for name, spec in value.items():
        if type(spec) is list:
            result[name] = tuple(spec)
        elif spec["type"] == "categorical":
            result[name] = Categorical(spec["values"])
        else:
            constructor = Integer if spec["type"] == "integer" else Continuous
            result[name] = constructor(spec["lower"], spec["upper"])
    return result


def check_workflow_config(problem: Any, *, model: str, acquisition: str, optimizer: str) -> Any:
    """Run native static compatibility rules on a ProblemSpec or its descriptor."""
    from robotorchan.workflow.problem import ProblemSpec
    from robotorchan.workflow.recommendation import check_compatibility

    if not isinstance(problem, ProblemSpec):
        validated = validate_config(problem)
        if validated["kind"] != "problem":
            _fail("$", "expected a ProblemSpec configuration")
        problem = build_component(validated)
    return check_compatibility(problem, model=model, acquisition=acquisition, optimizer=optimizer)


def _build_study(params: dict[str, Any], *, initial_trials: tuple = ()) -> Any:
    from robotorchan.study.study import create_study
    from robotorchan.workflow.components import SelectionStatus
    from robotorchan.workflow.problem import ProblemSpec

    model, model_kwargs = params.pop("model")
    acquisition, acquisition_kwargs = params.pop("acquisition")
    optimizer, optimizer_kwargs = params.pop("optimizer")
    space = params["search_space"]
    variable_space = space.resolve_variable_space()
    constraints = params.get("constraints")
    spec = ProblemSpec.from_variable_space(
        purpose="bayesian_optimization",
        variable_space=variable_space,
        candidate_constrained=constraints is not None and constraints.has_constraints,
    )
    decision = check_workflow_config(
        spec, model=model, acquisition=acquisition, optimizer=optimizer
    )
    if decision.status not in (SelectionStatus.COMPATIBLE, SelectionStatus.CONDITIONAL):
        _fail("$", f"Study selection {decision.status}: {decision.reasons or decision.conditions}")
    return create_study(
        **params,
        initial_trials=initial_trials,
        model=model,
        model_kwargs=model_kwargs,
        acquisition=acquisition,
        acquisition_kwargs=acquisition_kwargs,
        optimizer=optimizer,
        optimizer_kwargs=optimizer_kwargs,
    )


def build_component(
    config: Any, *, references: Mapping[str, Any] | None = None, initial_trials: tuple = ()
) -> Any:
    """Build the original native component using trusted runtime objects.

    Literal numeric arrays use CPU float64; classification labels use int64.
    Runtime references retain their identity, dtype and device. Mixed literal
    and referenced tensors must satisfy native compatibility requirements.
    initial_trials optionally restores native Trial snapshots for Study only;
    random number generator and optimizer state are not restored.
    Does not implicitly fit models or run optimization. Native constructor
    errors remain visible (e.g. invalid tensor shapes or incompatible models).
    """
    validated = validate_config(config)
    if initial_trials and validated["kind"] != "study":
        _fail("$", "initial_trials are only supported for Study")
    return _build(
        validated, {} if references is None else references, "$", initial_trials=initial_trials
    )
