"""Surrogate-model extensions and BoTorch-compatible wrappers."""

from collections.abc import Callable
from functools import cache
from importlib import import_module
from typing import Any, TypeVar, overload

from robotorchan.models.base import UnsupportedModelOperationError
from robotorchan.models.capabilities import (
    DocumentationLinks,
    HighDimensionalStrategy,
    InferenceType,
    InputType,
    ModelCapabilities,
    ModelRegistryEntry,
    PosteriorSamplingType,
    RobustnessType,
    TaskType,
)
from robotorchan.models.expressive.deep_gp import (
    MixedMultiTaskDeepGP,
    MixedSingleTaskDeepGP,
    MultiTaskDeepGP,
    SingleTaskDeepGP,
)
from robotorchan.models.expressive.infinite_width_bnn import (
    InfiniteWidthBNNGP,
    InfiniteWidthBNNKroneckerMultiTaskGP,
    InfiniteWidthBNNMultiTaskGP,
    MixedInfiniteWidthBNNGP,
    MixedInfiniteWidthBNNKroneckerMultiTaskGP,
    MixedInfiniteWidthBNNMultiTaskGP,
)
from robotorchan.models.expressive.spectral_mixture import (
    MixedSpectralMixtureGP,
    MixedSpectralMixtureKroneckerMultiTaskGP,
    MixedSpectralMixtureMultiTaskGP,
    SpectralMixtureGP,
    SpectralMixtureKroneckerMultiTaskGP,
    SpectralMixtureMultiTaskGP,
)
from robotorchan.models.factory import (
    get_model_builder,
    list_model_builders,
    list_model_names,
    public_constructors,
    resolve_model_class,
)
from robotorchan.models.heterogeneous import HeterogeneousModel
from robotorchan.models.high_dimensional.alebo import ALEBOGP
from robotorchan.models.high_dimensional.fully_bayesian import (
    MixedSaasFullyBayesianMultiTaskGP,
    MixedSaasFullyBayesianSingleTaskGP,
    SaasFullyBayesianMultiTaskGP,
    SaasFullyBayesianSingleTaskGP,
)
from robotorchan.models.high_dimensional.map_saas import (
    AdditiveMapSaasSingleTaskGP,
    EnsembleMapSaasSingleTaskGP,
    MixedAdditiveMapSaasSingleTaskGP,
    MixedEnsembleMapSaasSingleTaskGP,
)
from robotorchan.models.high_dimensional.reduced.base import (
    PCAGP,
    PLSGP,
    AutoEncoderGP,
    MixedAutoEncoderGP,
    MixedPCAGP,
    MixedPLSGP,
    MixedRandomProjectionGP,
    OutputPCAGP,
    OutputPLSGP,
    RandomProjectionGP,
    ReducedGP,
)
from robotorchan.models.high_dimensional.reduced.joint_multitask import (
    HybridAutoEncoderKroneckerMultiTaskGP,
    HybridAutoEncoderMultiTaskGP,
    JointEncoderKroneckerMultiTaskGP,
    JointEncoderMultiTaskGP,
    JointVAEKroneckerMultiTaskGP,
    JointVAEMultiTaskGP,
    MixedJointEncoderMultiTaskGP,
)
from robotorchan.models.high_dimensional.reduced.joint_neural import (
    HybridAutoEncoderGP,
    JointEncoderGP,
    MixedHybridAutoEncoderGP,
    MixedJointEncoderGP,
)
from robotorchan.models.high_dimensional.reduced.joint_vae import JointVAEGP, MixedJointVAEGP
from robotorchan.models.high_dimensional.reduced.mixed import MixedReducedGP
from robotorchan.models.high_dimensional.reduced.mixed_multitask import (
    MixedReducedKroneckerMultiTaskGP,
    MixedReducedMultiTaskGP,
)
from robotorchan.models.high_dimensional.reduced.multitask import (
    AutoEncoderKroneckerMultiTaskGP,
    AutoEncoderMultiTaskGP,
    PCAKroneckerMultiTaskGP,
    PCAMultiTaskGP,
    PLSKroneckerMultiTaskGP,
    PLSMultiTaskGP,
    RandomProjectionKroneckerMultiTaskGP,
    RandomProjectionMultiTaskGP,
    ReducedKroneckerMultiTaskGP,
    ReducedMultiTaskGP,
    SupervisedAutoEncoderKroneckerMultiTaskGP,
    SupervisedAutoEncoderMultiTaskGP,
    SupervisedVAEKroneckerMultiTaskGP,
    SupervisedVAEMultiTaskGP,
    VAEKroneckerMultiTaskGP,
    VAEMultiTaskGP,
)
from robotorchan.models.high_dimensional.reduced.supervised_neural import (
    MixedSupervisedAutoEncoderGP,
    SupervisedAutoEncoderGP,
)
from robotorchan.models.high_dimensional.reduced.vae import (
    VAEGP,
    MixedSupervisedVAEGP,
    MixedVAEGP,
    SupervisedVAEGP,
)
from robotorchan.models.non_gp.extra_trees import ExtraTreesSurrogate
from robotorchan.models.non_gp.gradient_boosting import GradientBoostingSurrogate
from robotorchan.models.non_gp.hist_gradient_boosting import HistGradientBoostingSurrogate
from robotorchan.models.non_gp.ngboost import NGBoostSurrogate
from robotorchan.models.non_gp.random_forest import RandomForestSurrogate
from robotorchan.models.preference.pairwise import MixedPairwiseGP, PairwiseGP
from robotorchan.models.registry import get_model_registry_entry
from robotorchan.models.robust.contaminated import (
    ContaminatedMultiTaskGP,
    ContaminatedSingleTaskGP,
    MixedContaminatedMultiTaskGP,
    MixedContaminatedSingleTaskGP,
)
from robotorchan.models.robust.joint_heteroskedastic import (
    JointHeteroskedasticSingleTaskGP,
    MixedJointHeteroskedasticSingleTaskGP,
)
from robotorchan.models.robust.nonstationary import (
    MixedNonstationaryMultiTaskGP,
    MixedNonstationarySingleTaskGP,
    NonstationaryKroneckerMultiTaskGP,
    NonstationaryMultiTaskGP,
    NonstationarySingleTaskGP,
)
from robotorchan.models.robust.replicate_noise import (
    MixedReplicateNoiseSingleTaskGP,
    ReplicateNoiseMultiFidelityGP,
    ReplicateNoiseSingleTaskGP,
)
from robotorchan.models.robust.robust import (
    HeteroskedasticMultiFidelityGP,
    HeteroskedasticMultiTaskGP,
    HeteroskedasticSingleTaskGP,
    MixedHeteroskedasticMultiTaskGP,
    MixedHeteroskedasticSingleTaskGP,
    MixedRobustRelevancePursuitMultiTaskGP,
    MixedRobustRelevancePursuitSingleTaskGP,
    RobustRelevancePursuitMultiTaskGP,
    RobustRelevancePursuitSingleTaskGP,
)
from robotorchan.models.robust.student_t import (
    MixedStudentTMultiTaskGP,
    MixedStudentTSingleTaskGP,
    StudentTMultiTaskGP,
    StudentTSingleTaskGP,
)
from robotorchan.models.standard.model_list import ModelListGP
from robotorchan.models.standard.multi_fidelity import (
    AdditiveMapSaasMultiFidelityGP,
    MapSaasMultiFidelityGP,
    MixedSingleTaskMultiFidelityGP,
    PCAMultiFidelityGP,
    PLSMultiFidelityGP,
    RandomProjectionMultiFidelityGP,
    SingleTaskMultiFidelityGP,
)
from robotorchan.models.standard.multitask import (
    KroneckerMultiTaskGP,
    MixedKroneckerMultiTaskGP,
    MixedMultiTaskGP,
    MultiTaskGP,
)
from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.models.standard.variational import (
    MixedSingleTaskVariationalGP,
    SingleTaskVariationalGP,
)
from robotorchan.models.structured.additive import MixedOrthogonalAdditiveGP, OrthogonalAdditiveGP
from robotorchan.models.structured.contextual import LCEAGP, LCEMGP, SACGP, MixedLCEMGP
from robotorchan.models.structured.heterogeneous import HeterogeneousMTGP, MixedHeterogeneousMTGP
from robotorchan.models.structured.hierarchical import (
    HierarchicalConditionalKernelGP,
    HierarchicalConditionalKernelMultiTaskGP,
    MixedHierarchicalConditionalKernelGP,
    MixedHierarchicalConditionalKernelMultiTaskGP,
)
from robotorchan.models.structured.higher_order import HigherOrderGP, MixedHigherOrderGP
from robotorchan.models.structured.latent_kronecker import LatentKroneckerGP, MixedLatentKroneckerGP
from robotorchan.models.uncertain.uncertain_categorical import UncertainCategoricalSingleTaskGP
from robotorchan.models.uncertain.uncertain_input import (
    MixedUncertainInputSingleTaskGP,
    UncertainInputSingleTaskGP,
)

__all__ = [
    "ALEBOGP",
    "LCEAGP",
    "LCEMGP",
    "PCAGP",
    "PLSGP",
    "SACGP",
    "VAEGP",
    "AdditiveMapSaasMultiFidelityGP",
    "AdditiveMapSaasSingleTaskGP",
    "AutoEncoderGP",
    "AutoEncoderKroneckerMultiTaskGP",
    "AutoEncoderMultiTaskGP",
    "ContaminatedMultiTaskGP",
    "ContaminatedSingleTaskGP",
    "DocumentationLinks",
    "EnsembleMapSaasSingleTaskGP",
    "ExtraTreesSurrogate",
    "GradientBoostingSurrogate",
    "HeterogeneousMTGP",
    "HeterogeneousModel",
    "HeteroskedasticMultiFidelityGP",
    "HeteroskedasticMultiTaskGP",
    "HeteroskedasticSingleTaskGP",
    "HierarchicalConditionalKernelGP",
    "HierarchicalConditionalKernelMultiTaskGP",
    "HighDimensionalStrategy",
    "HigherOrderGP",
    "HistGradientBoostingSurrogate",
    "HybridAutoEncoderGP",
    "HybridAutoEncoderKroneckerMultiTaskGP",
    "HybridAutoEncoderMultiTaskGP",
    "InferenceType",
    "InfiniteWidthBNNGP",
    "InfiniteWidthBNNKroneckerMultiTaskGP",
    "InfiniteWidthBNNMultiTaskGP",
    "InputType",
    "JointEncoderGP",
    "JointEncoderKroneckerMultiTaskGP",
    "JointEncoderMultiTaskGP",
    "JointHeteroskedasticSingleTaskGP",
    "JointVAEGP",
    "JointVAEKroneckerMultiTaskGP",
    "JointVAEMultiTaskGP",
    "KroneckerMultiTaskGP",
    "LatentKroneckerGP",
    "MapSaasMultiFidelityGP",
    "MixedAdditiveMapSaasSingleTaskGP",
    "MixedAutoEncoderGP",
    "MixedContaminatedMultiTaskGP",
    "MixedContaminatedSingleTaskGP",
    "MixedEnsembleMapSaasSingleTaskGP",
    "MixedHeterogeneousMTGP",
    "MixedHeteroskedasticMultiTaskGP",
    "MixedHeteroskedasticSingleTaskGP",
    "MixedHierarchicalConditionalKernelGP",
    "MixedHierarchicalConditionalKernelMultiTaskGP",
    "MixedHigherOrderGP",
    "MixedHybridAutoEncoderGP",
    "MixedInfiniteWidthBNNGP",
    "MixedInfiniteWidthBNNKroneckerMultiTaskGP",
    "MixedInfiniteWidthBNNMultiTaskGP",
    "MixedJointEncoderGP",
    "MixedJointEncoderMultiTaskGP",
    "MixedJointHeteroskedasticSingleTaskGP",
    "MixedJointVAEGP",
    "MixedKroneckerMultiTaskGP",
    "MixedLCEMGP",
    "MixedLatentKroneckerGP",
    "MixedMultiTaskDeepGP",
    "MixedMultiTaskGP",
    "MixedNonstationaryMultiTaskGP",
    "MixedNonstationarySingleTaskGP",
    "MixedOrthogonalAdditiveGP",
    "MixedPCAGP",
    "MixedPLSGP",
    "MixedPairwiseGP",
    "MixedRandomProjectionGP",
    "MixedReducedGP",
    "MixedReducedKroneckerMultiTaskGP",
    "MixedReducedMultiTaskGP",
    "MixedReplicateNoiseSingleTaskGP",
    "MixedRobustRelevancePursuitMultiTaskGP",
    "MixedRobustRelevancePursuitSingleTaskGP",
    "MixedSaasFullyBayesianMultiTaskGP",
    "MixedSaasFullyBayesianSingleTaskGP",
    "MixedSingleTaskDeepGP",
    "MixedSingleTaskGP",
    "MixedSingleTaskMultiFidelityGP",
    "MixedSingleTaskVariationalGP",
    "MixedSpectralMixtureGP",
    "MixedSpectralMixtureKroneckerMultiTaskGP",
    "MixedSpectralMixtureMultiTaskGP",
    "MixedStudentTMultiTaskGP",
    "MixedStudentTSingleTaskGP",
    "MixedSupervisedAutoEncoderGP",
    "MixedSupervisedVAEGP",
    "MixedUncertainInputSingleTaskGP",
    "MixedVAEGP",
    "ModelCapabilities",
    "ModelListGP",
    "ModelRegistryEntry",
    "MultiTaskDeepGP",
    "MultiTaskGP",
    "NGBoostSurrogate",
    "NonstationaryKroneckerMultiTaskGP",
    "NonstationaryMultiTaskGP",
    "NonstationarySingleTaskGP",
    "OrthogonalAdditiveGP",
    "OutputPCAGP",
    "OutputPLSGP",
    "PCAKroneckerMultiTaskGP",
    "PCAMultiFidelityGP",
    "PCAMultiTaskGP",
    "PLSKroneckerMultiTaskGP",
    "PLSMultiFidelityGP",
    "PLSMultiTaskGP",
    "PairwiseGP",
    "PosteriorSamplingType",
    "RandomForestSurrogate",
    "RandomProjectionGP",
    "RandomProjectionKroneckerMultiTaskGP",
    "RandomProjectionMultiFidelityGP",
    "RandomProjectionMultiTaskGP",
    "ReducedGP",
    "ReducedKroneckerMultiTaskGP",
    "ReducedMultiTaskGP",
    "ReplicateNoiseMultiFidelityGP",
    "ReplicateNoiseSingleTaskGP",
    "RobustRelevancePursuitMultiTaskGP",
    "RobustRelevancePursuitSingleTaskGP",
    "RobustnessType",
    "SaasFullyBayesianMultiTaskGP",
    "SaasFullyBayesianSingleTaskGP",
    "SingleTaskDeepGP",
    "SingleTaskGP",
    "SingleTaskMultiFidelityGP",
    "SingleTaskVariationalGP",
    "SpectralMixtureGP",
    "SpectralMixtureKroneckerMultiTaskGP",
    "SpectralMixtureMultiTaskGP",
    "StudentTMultiTaskGP",
    "StudentTSingleTaskGP",
    "SupervisedAutoEncoderGP",
    "SupervisedAutoEncoderKroneckerMultiTaskGP",
    "SupervisedAutoEncoderMultiTaskGP",
    "SupervisedVAEGP",
    "SupervisedVAEKroneckerMultiTaskGP",
    "SupervisedVAEMultiTaskGP",
    "TaskType",
    "UncertainCategoricalSingleTaskGP",
    "UncertainInputSingleTaskGP",
    "UnsupportedModelOperationError",
    "VAEKroneckerMultiTaskGP",
    "VAEMultiTaskGP",
    "create_model",
    "get_model_builder",
    "get_model_class",
    "get_model_constructor",
    "get_model_registry_entry",
    "list_model_builders",
    "list_models",
]


T = TypeVar("T")


@cache
def _factory_constructors() -> dict[str, type]:
    # Discovery belongs at the public facade, not in implementation modules.
    return public_constructors(
        import_module(__name__),
        import_module("robotorchan.models.classification"),
    )


def list_models(*, include_builders: bool = False) -> tuple[str, ...]:
    """List concrete model names; optionally include registered builder names."""
    names = list_model_names(_factory_constructors())
    if include_builders:
        return tuple(sorted(set(names) | set(list_model_builders(canonical=True))))
    return names


def get_model_class(name: str, /) -> type:
    """Resolve a public model constructor by exact name or registry ID."""
    return resolve_model_class(name, _factory_constructors())


def get_model_constructor(name: str, /) -> Callable[..., Any]:
    """Resolve the original class or builder, retaining its actual signature."""
    if name in list_model_builders() or name in list_model_builders(canonical=True):
        return get_model_builder(name)
    return get_model_class(name)


@overload
def create_model(model: Callable[..., T], /, *args: Any, **kwargs: Any) -> T: ...


@overload
def create_model(model: str, /, *args: Any, **kwargs: Any) -> Any: ...


def create_model(model: str | Callable[..., T], /, *args: Any, **kwargs: Any) -> T | Any:
    """Call the original class or builder without additional fitting or transformation."""
    constructor = get_model_constructor(model) if isinstance(model, str) else model
    if not callable(constructor):
        raise TypeError("model must be a registered name, class or callable")
    return constructor(*args, **kwargs)
