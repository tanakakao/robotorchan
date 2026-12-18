"""Shared infrastructure for robotorchan model wrappers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from numbers import Integral
from typing import Any, ClassVar

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models.kernels.categorical import CategoricalKernel
from botorch.models.transforms.input import InputTransform
from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior
from gpytorch.kernels import AdditiveKernel, Kernel, ProductKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood, MarginalLogLikelihood
from torch import Tensor


def normalize_feature_dims(
    dims: Sequence[int],
    input_dim: int,
    *,
    name: str = "dims",
    excluded_dims: Sequence[int] = (),
    require_nonempty: bool = True,
) -> tuple[int, ...]:
    """Normalize raw-space feature indices with structural-dimension validation.

    Python/NumPy integers and scalar integer tensors are accepted. Negative
    indices follow normal Python indexing. Duplicate dimensions are
    rejected after normalization, including aliases such as -1 and d - 1.
    excluded_dims is for structural task, fidelity, context, or hierarchy
    columns that must not be ordinary categorical design variables.
    """
    if input_dim < 1:
        raise ValueError("input_dim must be positive.")

    def _normalize(dim: int) -> int:
        # Iterating an integer tensor yields zero-dimensional integer tensors.
        if isinstance(dim, Tensor) and dim.ndim == 0:
            dim = dim.item()
        if isinstance(dim, bool) or not isinstance(dim, Integral):
            raise ValueError(f"{name} entries must be integer feature indices.")
        value = int(dim)
        if value < 0:
            value += input_dim
        if value < 0 or value >= input_dim:
            raise ValueError(
                f"{name} entries must index the raw input dimension {input_dim}; got {dim}."
            )
        return value

    normalized = tuple(_normalize(dim) for dim in dims)
    if require_nonempty and not normalized:
        raise ValueError(f"{name} must contain at least one dimension.")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must not contain duplicate dimensions after normalization.")

    excluded = tuple(_normalize(dim) for dim in excluded_dims)
    overlap = sorted(set(normalized).intersection(excluded))
    if overlap:
        raise ValueError(f"{name} must not overlap structural dimensions {overlap}.")
    return normalized


def indexed_feature_count(values: Tensor, *, name: str) -> int:
    """Validate raw non-negative integer IDs and return the IndexKernel size.

    IDs need not be consecutive; the kernel indexes up to the largest ID.
    Never round a fractional identifier into a different structural level.
    """
    identifiers = "task identifiers" if name == "task_feature" else "identifiers"
    if not values.numel() or not torch.isfinite(values).all():
        raise ValueError(f"{name} must contain finite integer {identifiers}.")
    if not torch.equal(values, values.round()):
        raise ValueError(f"{name} values must be integer {identifiers}.")
    if (values < 0).any():
        raise ValueError(f"{name} values must be non-negative.")
    return int(values.max().item()) + 1


def continuous_feature_dims(
    input_dim: int,
    *,
    cat_dims: Sequence[int],
    excluded_dims: Sequence[int] = (),
) -> tuple[int, ...]:
    """Return ordinary continuous design dimensions in raw-input coordinates."""
    categorical = normalize_feature_dims(cat_dims, input_dim, name="cat_dims")
    structural = normalize_feature_dims(
        excluded_dims,
        input_dim,
        name="excluded_dims",
        require_nonempty=False,
    )
    occupied = set(categorical).union(structural)
    return tuple(dim for dim in range(input_dim) if dim not in occupied)


ContinuousKernelFactory = Callable[[torch.Size, int, list[int]], Kernel]


def make_mixed_covar_module(
    *,
    input_dim: int,
    cat_dims: Sequence[int],
    excluded_dims: Sequence[int] = (),
    batch_shape: torch.Size | None = None,
    cont_kernel_factory: ContinuousKernelFactory | None = None,
) -> Kernel:
    """Build a native mixed covariance over ordinary design dimensions.

    Structural dimensions are excluded from both continuous and categorical
    covariance components. The default follows BoTorch's MixedSingleTaskGP
    structure: continuous + categorical + their interaction.
    """
    batch_shape = torch.Size() if batch_shape is None else batch_shape
    categorical = normalize_feature_dims(
        cat_dims,
        input_dim,
        name="cat_dims",
        excluded_dims=excluded_dims,
    )
    continuous = continuous_feature_dims(
        input_dim,
        cat_dims=categorical,
        excluded_dims=excluded_dims,
    )

    def categorical_kernel(*, scaled: bool) -> Kernel:
        kernel: Kernel = CategoricalKernel(
            batch_shape=batch_shape,
            ard_num_dims=len(categorical),
            active_dims=list(categorical),
        )
        return ScaleKernel(kernel, batch_shape=batch_shape) if scaled else kernel

    if not continuous:
        return categorical_kernel(scaled=True)

    def continuous_kernel() -> Kernel:
        if cont_kernel_factory is not None:
            return cont_kernel_factory(batch_shape, len(continuous), list(continuous))
        return get_covar_module_with_dim_scaled_prior(
            ard_num_dims=len(continuous),
            batch_shape=batch_shape,
            active_dims=list(continuous),
        )

    return AdditiveKernel(
        continuous_kernel(),
        categorical_kernel(scaled=True),
        ProductKernel(continuous_kernel(), categorical_kernel(scaled=False)),
    )


class CategoricalOneHotInputTransform(InputTransform):
    """Model-owned one-hot transform for mixed models that need numeric inputs."""

    def __init__(
        self,
        train_X: Tensor,
        cat_dims: Sequence[int],
        *,
        excluded_dims: Sequence[int] = (),
        categorical_values: Mapping[int, Sequence[float]] | None = None,
    ) -> None:
        super().__init__()
        self.transform_on_train = True
        self.transform_on_eval = True
        self.transform_on_fantasize = True
        self.raw_input_dim = train_X.shape[-1]
        self.cat_dims = normalize_feature_dims(
            cat_dims,
            self.raw_input_dim,
            name="cat_dims",
            excluded_dims=excluded_dims,
        )
        self._category_buffer_names = tuple(
            f"_category_values_{index}" for index in range(len(self.cat_dims))
        )
        declared = {}
        if categorical_values is not None:
            dims = normalize_feature_dims(
                tuple(categorical_values), self.raw_input_dim, name="categorical_values"
            )
            if set(dims) != set(self.cat_dims):
                raise ValueError("categorical_values must specify exactly cat_dims.")
            declared = dict(zip(dims, categorical_values.values(), strict=True))
        encoded_input_dim = self.raw_input_dim
        for name, dim in zip(self._category_buffer_names, self.cat_dims, strict=True):
            observed = train_X[..., dim]
            values = (
                torch.as_tensor(declared[dim], dtype=train_X.dtype, device=train_X.device)
                if dim in declared
                else torch.unique(observed)
            )
            if (
                values.ndim != 1
                or not values.numel()
                or not torch.isfinite(values).all()
                or torch.unique(values).numel() != values.numel()
            ):
                raise ValueError("categorical_values must contain unique finite scalar codes.")
            if not (observed.unsqueeze(-1) == values).any(dim=-1).all():
                raise ValueError(f"Training data contains an undeclared category in feature {dim}.")
            values = values.sort().values.detach().clone()
            self.register_buffer(name, values)
            encoded_input_dim += values.numel() - 1
        self.encoded_input_dim = encoded_input_dim

    @property
    def category_values(self) -> tuple[Tensor, ...]:
        """Declared category vocabulary (observed by default) in cat_dims order."""
        return tuple(getattr(self, name) for name in self._category_buffer_names)

    def transform(self, X: Tensor) -> Tensor:
        """One-hot encode categorical columns in a raw mixed-space tensor."""
        if X.shape[-1] != self.raw_input_dim:
            raise ValueError(
                f"Expected inputs with {self.raw_input_dim} features, got {X.shape[-1]}."
            )
        value_by_dim = dict(zip(self.cat_dims, self.category_values, strict=True))
        parts: list[Tensor] = []
        start = 0
        for dim in sorted(value_by_dim):
            if start < dim:
                parts.append(X[..., start:dim])
            values = value_by_dim[dim].to(device=X.device, dtype=X.dtype)
            shape = (1,) * (X.ndim - 1) + (values.numel(),)
            encoded = X[..., dim : dim + 1] == values.reshape(shape)
            if not torch.all(encoded.sum(dim=-1) == 1):
                raise ValueError(f"Input contains an unseen category in categorical feature {dim}.")
            parts.append(encoded.to(dtype=X.dtype))
            start = dim + 1
        if start < self.raw_input_dim:
            parts.append(X[..., start:])
        return torch.cat(parts, dim=-1)

    def encoded_scalar_index(self, raw_dim: int) -> int:
        """Map one non-categorical raw feature to its encoded scalar index."""
        normalized = normalize_feature_dims([raw_dim], self.raw_input_dim, name="raw_dim")[0]
        if normalized in self.cat_dims:
            raise ValueError("Categorical features do not map to one scalar index.")
        value_by_dim = dict(zip(self.cat_dims, self.category_values, strict=True))
        offset = 0
        for dim in range(self.raw_input_dim):
            if dim == normalized:
                return offset
            offset += value_by_dim[dim].numel() if dim in value_by_dim else 1
        raise RuntimeError("Failed to map raw feature index.")

    def equals(self, other: InputTransform) -> bool:
        """Return whether another transform has the same encoding contract."""
        return (
            isinstance(other, CategoricalOneHotInputTransform)
            and self.raw_input_dim == other.raw_input_dim
            and self.cat_dims == other.cat_dims
            and super().equals(other)
        )


class UnsupportedModelOperationError(RuntimeError):
    """Raised when a common robotorchan operation is unsupported by a model."""


class RawDataMixin:
    """Provide provenance snapshots for caller-supplied raw tensors.

    Raw tensors are detached, cloned, and registered as non-persistent buffers.
    They therefore follow model device / dtype changes, but are intentionally
    excluded from ``state_dict`` so that BoTorch-internal model cloning and
    parameter loading are not affected by robotorchan-only provenance data.

    The snapshots represent tensors supplied to the wrapper constructor before
    BoTorch transforms or preprocessing. They are intentionally not rewritten by
    later model-update operations such as ``condition_on_observations`` or
    ``fantasize``.

    This keeps provenance separate from BoTorch's current training state. Use
    native BoTorch attributes such as ``train_inputs`` and ``train_targets``
    when the current conditioned / fantasy training state is required.
    """

    _RAW_BUFFER_PREFIX: ClassVar[str] = "_raw_"
    _raw_data_names: tuple[str, ...]

    def _store_raw_tensor(
        self, name: str, tensor: Tensor | None, *, owned_snapshot: bool = False
    ) -> None:
        """Store one raw tensor under a stable robotorchan name.

        Args:
            name: Public raw-data name without the ``raw_`` prefix, for example
                ``train_X`` or ``comparisons``.
            tensor: Tensor supplied by the caller, or ``None`` when the concept
                applies but no tensor was supplied.
            owned_snapshot: True only for a detached, independent constructor
                snapshot already created by the wrapper. Transfer its ownership
                to the buffer rather than copying it a second time.

        Raises:
            ValueError: If ``name`` is empty or cannot be used as a PyTorch
                buffer name.
        """
        if not name or "." in name:
            raise ValueError("Raw-data names must be non-empty and cannot contain '.'.")

        buffer_name = f"{self._RAW_BUFFER_PREFIX}{name}"
        value = tensor
        if tensor is not None and not owned_snapshot:
            value = tensor.detach().clone()

        buffers = getattr(self, "_buffers", {})
        if buffer_name in buffers:
            setattr(self, buffer_name, value)
        else:
            self.register_buffer(buffer_name, value, persistent=False)

        names = list(getattr(self, "_raw_data_names", ()))
        if name not in names:
            names.append(name)
        self._raw_data_names = tuple(names)

    def _get_raw_tensor(self, name: str) -> Tensor | None:
        """Return a raw tensor previously stored with ``_store_raw_tensor``."""
        return getattr(self, f"{self._RAW_BUFFER_PREFIX}{name}")

    @property
    def raw_data_names(self) -> tuple[str, ...]:
        """Names of the constructor-level raw-data snapshots retained by the model."""
        return getattr(self, "_raw_data_names", ())

    @property
    def raw_data(self) -> dict[str, Tensor | None]:
        """Return all constructor-level raw-data snapshots retained by the wrapper.

        The returned dictionary is a new mapping, while tensor values refer to
        the model-owned buffers.
        """
        return {name: self._get_raw_tensor(name) for name in self.raw_data_names}


class SupervisedTrainingDataMixin(RawDataMixin):
    """Common raw-data convention for supervised surrogate models."""

    _raw_train_X: Tensor
    _raw_train_Y: Tensor
    _raw_train_Yvar: Tensor | None

    def _store_supervised_training_data(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        train_Yvar: Tensor | None = None,
        *,
        owned_snapshot: bool = False,
    ) -> None:
        """Store independent raw tensors, optionally transferring existing snapshots."""
        self._store_raw_tensor("train_X", train_X, owned_snapshot=owned_snapshot)
        self._store_raw_tensor("train_Y", train_Y, owned_snapshot=owned_snapshot)
        self._store_raw_tensor("train_Yvar", train_Yvar, owned_snapshot=owned_snapshot)

    @property
    def raw_train_X(self) -> Tensor:
        """Constructor-supplied inputs before any model input transform."""
        value = self._get_raw_tensor("train_X")
        if value is None:  # pragma: no cover - guarded by constructor contract
            raise RuntimeError("raw_train_X was unexpectedly stored as None.")
        return value

    @property
    def raw_train_Y(self) -> Tensor:
        """Constructor-supplied outcomes before any model outcome transform."""
        value = self._get_raw_tensor("train_Y")
        if value is None:  # pragma: no cover - guarded by constructor contract
            raise RuntimeError("raw_train_Y was unexpectedly stored as None.")
        return value

    @property
    def raw_train_Yvar(self) -> Tensor | None:
        """Constructor-supplied observation variances, if any."""
        return self._get_raw_tensor("train_Yvar")


class ModelTrainingMixin:
    """Describe common training-objective capabilities of a wrapper."""

    supports_mll: ClassVar[bool] = False
    supports_fit: ClassVar[bool] = False

    def make_mll(self) -> MarginalLogLikelihood:
        """Construct this model's marginal-likelihood training objective.

        Raises:
            UnsupportedModelOperationError: If the model does not use an MLL
                style training objective.
        """
        raise UnsupportedModelOperationError(f"{type(self).__name__} does not support make_mll().")


class FittableModelMixin(ModelTrainingMixin):
    """Capability contract for models trained through an explicit fit step."""

    supports_fit: ClassVar[bool] = True

    def fit(self) -> None:
        """Fit model-specific parameters from constructor-level training data."""
        raise NotImplementedError


class NonGPModelMixin(SupervisedTrainingDataMixin, FittableModelMixin):
    """Common capability contract for supervised non-GP BoTorch surrogates."""

    supports_mll: ClassVar[bool] = False
    supports_input_gradients: ClassVar[bool] = False


class ExactGPModelMixin(SupervisedTrainingDataMixin, ModelTrainingMixin):
    """Common conveniences for exact GPyTorch models."""

    supports_mll: ClassVar[bool] = True

    def make_mll(self) -> ExactMarginalLogLikelihood:
        """Construct the exact marginal log likelihood for this model."""
        return ExactMarginalLogLikelihood(self.likelihood, self)


class FittableExactGPModelMixin(ExactGPModelMixin):
    """Opt-in convenient fitting for standard exact GP wrappers only.

    Special-loss, fully Bayesian, variational, and joint-neural models must not
    inherit this mixin without a separately verified training contract.
    """

    supports_fit: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Do not enable native MLL fitting implicitly for specialized subclasses."""
        super().__init_subclass__(**kwargs)
        if "supports_fit" not in cls.__dict__:
            cls.supports_fit = False

    def fit(self, *, optimizer_kwargs: dict[str, Any] | None = None) -> None:
        """Fit stored GP observations using BoTorch's native MLL optimizer.

        Args:
            optimizer_kwargs: Optional settings for the native MLL optimizer.

        Returns:
            None, consistent with existing non-GP fit interfaces.
        """
        if not self.supports_fit:
            raise UnsupportedModelOperationError(f"{type(self).__name__} does not support fit().")
        fit_gpytorch_mll(self.make_mll(), optimizer_kwargs=optimizer_kwargs)
