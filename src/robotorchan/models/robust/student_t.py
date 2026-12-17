"""Variational GP surrogate with Student-t observation noise."""

from __future__ import annotations

import math
from numbers import Integral

import torch
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.kernels import IndexKernel, Kernel, MaternKernel, ProductKernel
from gpytorch.likelihoods import StudentTLikelihood
from torch import Tensor, nn

from robotorchan.models.base import (
    ContinuousKernelFactory,
    RawDataMixin,
    indexed_feature_count,
    make_mixed_covar_module,
    normalize_feature_dims,
)
from robotorchan.models.standard.variational import (
    MixedSingleTaskVariationalGP,
    SingleTaskVariationalGP,
)


class _RobustObservationFitMixin:
    """Adam fitting for variational models with explicit observation losses."""

    supports_fit = True

    def fit(self, *, steps: int = 100, lr: float = 0.03) -> None:
        """Minimize the model's existing training_loss() for the requested steps."""
        self._validate_fit_settings(steps, lr)
        was_training = self.training
        self.train()
        try:
            optimizer = torch.optim.Adam(self.parameters(), lr=lr)
            for _ in range(steps):
                self._observation_fit_step(optimizer)
        except Exception:
            self.train(was_training)
            raise
        self.eval()

    @staticmethod
    def _validate_fit_settings(steps: int, lr: float) -> None:
        if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
            raise ValueError("steps must be at least 1 and integer-valued.")
        if isinstance(lr, bool) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be positive and finite.")

    def _observation_fit_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Reject nonfinite losses and gradients before an Adam update."""
        optimizer.zero_grad()
        loss = self.training_loss()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite observation loss.")
        loss.backward()
        if any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in self.parameters()
        ):
            optimizer.zero_grad()
            raise FloatingPointError("Nonfinite observation gradient.")
        optimizer.step()


class _StudentTGPBase(_RobustObservationFitMixin, RawDataMixin, nn.Module):
    """Shared Student-t variational training and posterior contract."""

    supports_mll = False

    @property
    def num_outputs(self) -> int:
        return 1

    @property
    def likelihood(self) -> StudentTLikelihood:
        return self.response_model.likelihood

    @property
    def raw_train_X(self) -> Tensor:
        value = self._get_raw_tensor("train_X")
        if value is None:
            raise RuntimeError("raw_train_X was unexpectedly stored as None.")
        return value

    @property
    def raw_train_Y(self) -> Tensor:
        value = self._get_raw_tensor("train_Y")
        if value is None:
            raise RuntimeError("raw_train_Y was unexpectedly stored as None.")
        return value

    @property
    def raw_train_Yvar(self) -> None:
        return None

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.response_model.model.variational_strategy._clear_cache()
        return result

    def make_mll(self):
        raise RuntimeError("Use training_loss() for Student-t variational inference.")

    def posterior(self, X: Tensor, **kwargs) -> GPyTorchPosterior:
        self.response_model.model.variational_strategy._clear_cache()
        return self.response_model.posterior(X, **kwargs)

    def training_loss(self) -> Tensor:
        X = self.raw_train_X
        Y = self.raw_train_Y.squeeze(-1)
        output = self.response_model.model(X)
        expected_log_prob = self.likelihood.expected_log_prob(Y, output).sum()
        kl = self.response_model.model.variational_strategy.kl_divergence().sum()
        return (-expected_log_prob + kl) / X.shape[-2]


class StudentTSingleTaskGP(_StudentTGPBase):
    """Scalar variational GP with a heavy-tailed Student-t likelihood."""

    supports_mll = False

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        *,
        num_inducing: int = 32,
        df: float = 4.0,
        covar_module: Kernel | None = None,
    ) -> None:
        super().__init__()
        if train_Y.shape[-1] != 1:
            raise ValueError("train_Y must have a single output.")
        if num_inducing < 1:
            raise ValueError("num_inducing must be positive.")
        if not math.isfinite(df) or df <= 2:
            raise ValueError("df must be greater than 2 and finite for observation variance.")

        likelihood = StudentTLikelihood()
        likelihood.initialize(deg_free=df)
        inducing = min(int(num_inducing), train_X.shape[-2])
        self.response_model = SingleTaskVariationalGP(
            train_X,
            train_Y,
            likelihood=likelihood,
            covar_module=covar_module,
            inducing_points=inducing,
        )
        self._store_raw_tensor("train_X", train_X.detach().clone())
        self._store_raw_tensor("train_Y", train_Y.detach().clone())
        self._store_raw_tensor("train_Yvar", None)


class MixedStudentTSingleTaskGP(_StudentTGPBase):
    """Student-t variational GP with native mixed continuous/categorical covariance."""

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        *,
        cat_dims: list[int],
        num_inducing: int = 32,
        df: float = 4.0,
        cont_kernel_factory: ContinuousKernelFactory | None = None,
    ) -> None:
        super().__init__()
        if train_Y.shape[-1] != 1:
            raise ValueError("train_Y must have a single output.")
        if num_inducing < 1:
            raise ValueError("num_inducing must be positive.")
        if not math.isfinite(df) or df <= 2:
            raise ValueError("df must be greater than 2 and finite for observation variance.")
        likelihood = StudentTLikelihood()
        likelihood.initialize(deg_free=df)
        inducing = min(int(num_inducing), train_X.shape[-2])
        self.response_model = MixedSingleTaskVariationalGP(
            train_X,
            train_Y,
            cat_dims=cat_dims,
            cont_kernel_factory=cont_kernel_factory,
            likelihood=likelihood,
            inducing_points=inducing,
        )
        self.cat_dims = self.response_model.cat_dims
        self._store_raw_tensor("train_X", train_X)
        self._store_raw_tensor("train_Y", train_Y)
        self._store_raw_tensor("train_Yvar", None)


def _multitask_covar_module(
    train_X: Tensor,
    task_feature: int,
    *,
    cat_dims: list[int] | None = None,
):
    """Build an ICM-style covariance for long-format variational models."""
    input_dim = train_X.shape[-1]
    task_dim = normalize_feature_dims([task_feature], input_dim, name="task_feature")[0]
    data_dims = [dim for dim in range(input_dim) if dim != task_dim]
    if cat_dims is None:
        data_covar = MaternKernel(nu=2.5, active_dims=data_dims)
    else:
        normalized_cat_dims = normalize_feature_dims(
            cat_dims, input_dim, name="cat_dims", excluded_dims=[task_dim]
        )
        data_covar = make_mixed_covar_module(
            input_dim=input_dim,
            cat_dims=normalized_cat_dims,
            excluded_dims=[task_dim],
            batch_shape=train_X.shape[:-2],
        )
    num_tasks = indexed_feature_count(train_X[..., task_dim], name="task_feature")
    task_covar = IndexKernel(num_tasks=num_tasks, active_dims=[task_dim])
    return ProductKernel(data_covar, task_covar), task_dim


class StudentTMultiTaskGP(_StudentTGPBase):
    """Long-format multi-task variational GP with Student-t observations."""

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        task_feature: int,
        *,
        num_inducing: int = 32,
        df: float = 4.0,
        covar_module: Kernel | None = None,
        learn_inducing_points: bool = False,
    ) -> None:
        super().__init__()
        if train_Y.shape[-1] != 1:
            raise ValueError("train_Y must have a single output.")
        if num_inducing < 1:
            raise ValueError("num_inducing must be positive.")
        if not math.isfinite(df) or df <= 2:
            raise ValueError("df must be greater than 2 and finite for observation variance.")
        default_covar, task_dim = _multitask_covar_module(train_X, task_feature)
        covar_module = default_covar if covar_module is None else covar_module
        likelihood = StudentTLikelihood()
        likelihood.initialize(deg_free=df)
        self.response_model = SingleTaskVariationalGP(
            train_X,
            train_Y,
            likelihood=likelihood,
            covar_module=covar_module,
            inducing_points=min(int(num_inducing), train_X.shape[-2]),
            learn_inducing_points=learn_inducing_points,
        )
        self.task_feature = task_dim
        self._store_raw_tensor("train_X", train_X.detach().clone())
        self._store_raw_tensor("train_Y", train_Y.detach().clone())
        self._store_raw_tensor("train_Yvar", None)


class MixedStudentTMultiTaskGP(StudentTMultiTaskGP):
    """Student-t multi-task GP with mixed data covariance and task covariance."""

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        task_feature: int,
        *,
        cat_dims: list[int],
        num_inducing: int = 32,
        df: float = 4.0,
        covar_module: Kernel | None = None,
        learn_inducing_points: bool = False,
    ) -> None:
        _StudentTGPBase.__init__(self)
        if train_Y.shape[-1] != 1:
            raise ValueError("train_Y must have a single output.")
        if num_inducing < 1:
            raise ValueError("num_inducing must be positive.")
        if not math.isfinite(df) or df <= 2:
            raise ValueError("df must be greater than 2 and finite for observation variance.")
        default_covar, task_dim = _multitask_covar_module(train_X, task_feature, cat_dims=cat_dims)
        covar_module = default_covar if covar_module is None else covar_module
        likelihood = StudentTLikelihood()
        likelihood.initialize(deg_free=df)
        self.response_model = SingleTaskVariationalGP(
            train_X,
            train_Y,
            likelihood=likelihood,
            covar_module=covar_module,
            inducing_points=min(int(num_inducing), train_X.shape[-2]),
            learn_inducing_points=learn_inducing_points,
        )
        self.task_feature = task_dim
        self.cat_dims = tuple(
            normalize_feature_dims(
                cat_dims,
                train_X.shape[-1],
                name="cat_dims",
                excluded_dims=[task_dim],
            )
        )
        self._store_raw_tensor("train_X", train_X.detach().clone())
        self._store_raw_tensor("train_Y", train_Y.detach().clone())
        self._store_raw_tensor("train_Yvar", None)
