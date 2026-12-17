"""Multi-task GP wrappers with robotorchan model conventions."""

from __future__ import annotations

from typing import Any, Literal

import torch
from botorch.acquisition.objective import PosteriorTransform
from botorch.models import (
    KroneckerMultiTaskGP as BoTorchKroneckerMultiTaskGP,
)
from botorch.models import (
    MultiTaskGP as BoTorchMultiTaskGP,
)
from botorch.models.gpytorch import GPyTorchModel
from botorch.models.transforms.input import InputTransform
from botorch.models.transforms.outcome import OutcomeTransform
from botorch.posteriors import Posterior
from botorch.utils.types import DEFAULT, _DefaultType
from gpytorch.likelihoods import Likelihood, MultitaskGaussianLikelihood
from gpytorch.module import Module
from gpytorch.priors import Prior
from torch import Tensor

from robotorchan.models.base import (
    ContinuousKernelFactory,
    FittableExactGPModelMixin,
    make_mixed_covar_module,
    normalize_feature_dims,
)


class MultiTaskGP(FittableExactGPModelMixin, BoTorchMultiTaskGP):
    """BoTorch ``MultiTaskGP`` with robotorchan convenience features.

    BoTorch's long-format multi-task representation is preserved unchanged:
    ``train_X`` contains the task feature and ``train_Y`` contains one observed
    outcome per row. robotorchan only retains the caller-supplied raw tensors
    and provides the common exact-GP training interface.
    """

    supports_fit = True

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        task_feature: int,
        train_Yvar: Tensor | None = None,
        mean_module: Module | None = None,
        covar_module: Module | None = None,
        likelihood: Likelihood | None = None,
        task_covar_prior: Prior | _DefaultType | None = DEFAULT,
        output_tasks: list[int] | None = None,
        rank: int | None = None,
        all_tasks: list[int] | None = None,
        outcome_transform: OutcomeTransform | _DefaultType | None = DEFAULT,
        input_transform: InputTransform | None = None,
        validate_task_values: bool = True,
    ) -> None:
        """Initialize the model while retaining caller-supplied raw tensors."""
        raw_train_X = train_X.detach().clone()
        raw_train_Y = train_Y.detach().clone()
        raw_train_Yvar = None if train_Yvar is None else train_Yvar.detach().clone()

        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            task_feature=task_feature,
            train_Yvar=train_Yvar,
            mean_module=mean_module,
            covar_module=covar_module,
            likelihood=likelihood,
            task_covar_prior=task_covar_prior,
            output_tasks=output_tasks,
            rank=rank,
            all_tasks=all_tasks,
            outcome_transform=outcome_transform,
            input_transform=input_transform,
            validate_task_values=validate_task_values,
        )
        self._store_supervised_training_data(
            train_X=raw_train_X,
            train_Y=raw_train_Y,
            train_Yvar=raw_train_Yvar,
            owned_snapshot=True,
        )


class MixedMultiTaskGP(MultiTaskGP):
    """ICM multi-task GP for mixed continuous/categorical input spaces.

    ``task_feature`` remains a structural task indicator handled by BoTorch's
    task covariance. ``cat_dims`` identifies categorical *data* features in the
    original ``train_X`` column numbering and must not include ``task_feature``.
    The data covariance follows robotorchan's shared mixed-kernel convention:
    continuous + categorical + continuous/categorical interaction.
    """

    supports_fit = True

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        task_feature: int,
        cat_dims: list[int],
        train_Yvar: Tensor | None = None,
        mean_module: Module | None = None,
        cont_kernel_factory: ContinuousKernelFactory | None = None,
        likelihood: Likelihood | None = None,
        task_covar_prior: Prior | _DefaultType | None = DEFAULT,
        output_tasks: list[int] | None = None,
        rank: int | None = None,
        all_tasks: list[int] | None = None,
        outcome_transform: OutcomeTransform | _DefaultType | None = DEFAULT,
        input_transform: InputTransform | None = None,
        validate_task_values: bool = True,
    ) -> None:
        """Initialize a mixed-input multi-task GP."""
        input_dim = train_X.shape[-1]
        resolved_task_feature = normalize_feature_dims(
            [task_feature], input_dim, name="task_feature"
        )[0]
        normalized_cat_dims = normalize_feature_dims(
            cat_dims,
            input_dim,
            name="cat_dims",
            excluded_dims=[resolved_task_feature],
        )

        data_covar_module = make_mixed_covar_module(
            input_dim=input_dim,
            cat_dims=normalized_cat_dims,
            excluded_dims=[resolved_task_feature],
            batch_shape=train_X.shape[:-2],
            cont_kernel_factory=cont_kernel_factory,
        )
        # BoTorch assigns non-task active_dims to custom kernels whose top-level
        # active_dims is None. Our child kernels already use original train_X
        # column indices, so preserve that coordinate system at the top level.
        data_covar_module.active_dims = torch.arange(input_dim, device=train_X.device)

        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            task_feature=task_feature,
            train_Yvar=train_Yvar,
            mean_module=mean_module,
            covar_module=data_covar_module,
            likelihood=likelihood,
            task_covar_prior=task_covar_prior,
            output_tasks=output_tasks,
            rank=rank,
            all_tasks=all_tasks,
            outcome_transform=outcome_transform,
            input_transform=input_transform,
            validate_task_values=validate_task_values,
        )
        self.cat_dims = tuple(normalized_cat_dims)


class KroneckerMultiTaskGP(FittableExactGPModelMixin, BoTorchKroneckerMultiTaskGP):
    """BoTorch ``KroneckerMultiTaskGP`` with robotorchan conveniences.

    This preserves BoTorch's block-design representation, where every task is
    observed at every row of ``train_X`` and ``train_Y`` has shape ``n x m``.
    ``raw_train_Yvar`` is retained as ``None`` because the upstream constructor
    does not accept per-observation ``train_Yvar``.

    ``posterior_mode='exact'`` uses the public generic GPyTorch posterior
    path instead of Matheron joint-prior sampling. This avoids the singular
    train/test prior root at coincident points but can cost more memory.
    The native structured path remains the default.
    """

    supports_fit = True

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        likelihood: MultitaskGaussianLikelihood | None = None,
        data_covar_module: Module | None = None,
        task_covar_prior: Prior | None = None,
        rank: int | None = None,
        outcome_transform: OutcomeTransform | None = None,
        input_transform: InputTransform | None = None,
        *,
        posterior_mode: Literal["native", "exact"] = "native",
        **kwargs: Any,
    ) -> None:
        """Initialize the model while retaining caller-supplied raw tensors."""
        if posterior_mode not in ("native", "exact"):
            raise ValueError("posterior_mode must be 'native' or 'exact'.")
        raw_train_X = train_X.detach().clone()
        raw_train_Y = train_Y.detach().clone()

        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            likelihood=likelihood,
            data_covar_module=data_covar_module,
            task_covar_prior=task_covar_prior,
            rank=rank,
            outcome_transform=outcome_transform,
            input_transform=input_transform,
            **kwargs,
        )
        self.posterior_mode = posterior_mode
        self._store_supervised_training_data(
            train_X=raw_train_X,
            train_Y=raw_train_Y,
            train_Yvar=None,
            owned_snapshot=True,
        )

    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform: PosteriorTransform | None = None,
    ) -> Posterior:
        """Select one posterior representation consistently for an entire model."""
        if self.posterior_mode == "native":
            return super().posterior(
                X,
                output_indices=output_indices,
                observation_noise=observation_noise,
                posterior_transform=posterior_transform,
            )
        if output_indices is not None and output_indices != list(range(self.num_outputs)):
            raise NotImplementedError("Exact Kronecker posterior requires all output tasks.")
        if isinstance(observation_noise, Tensor):
            raise NotImplementedError("Use boolean observation_noise for the exact posterior.")
        return GPyTorchModel.posterior(
            self,
            X,
            observation_noise=observation_noise,
            posterior_transform=posterior_transform,
        )


class MixedKroneckerMultiTaskGP(KroneckerMultiTaskGP):
    """Kronecker multi-task GP for mixed continuous/categorical inputs.

    The block-design task representation is unchanged from BoTorch's
    ``KroneckerMultiTaskGP``: task identity lives in the output dimension of
    ``train_Y`` rather than in ``train_X``. Therefore ``cat_dims`` applies
    directly to the columns of ``train_X`` used by the data covariance.
    """

    supports_fit = True

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        cat_dims: list[int],
        likelihood: MultitaskGaussianLikelihood | None = None,
        cont_kernel_factory: ContinuousKernelFactory | None = None,
        task_covar_prior: Prior | None = None,
        rank: int | None = None,
        outcome_transform: OutcomeTransform | None = None,
        input_transform: InputTransform | None = None,
        *,
        posterior_mode: Literal["native", "exact"] = "native",
        **kwargs: Any,
    ) -> None:
        """Initialize a mixed-input Kronecker multi-task GP."""
        input_dim = train_X.shape[-1]
        normalized_cat_dims = normalize_feature_dims(cat_dims, input_dim, name="cat_dims")
        data_covar_module = make_mixed_covar_module(
            input_dim=input_dim,
            cat_dims=normalized_cat_dims,
            batch_shape=train_X.shape[:-2],
            cont_kernel_factory=cont_kernel_factory,
        )

        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            likelihood=likelihood,
            data_covar_module=data_covar_module,
            task_covar_prior=task_covar_prior,
            rank=rank,
            outcome_transform=outcome_transform,
            input_transform=input_transform,
            posterior_mode=posterior_mode,
            **kwargs,
        )
        self.cat_dims = tuple(normalized_cat_dims)
