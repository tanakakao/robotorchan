"""Variational GP wrapper with robotorchan model conventions."""

from __future__ import annotations

import math
from numbers import Integral

import torch
from botorch.models import SingleTaskVariationalGP as BoTorchSingleTaskVariationalGP
from botorch.models.transforms.input import InputTransform
from botorch.models.transforms.outcome import OutcomeTransform
from botorch.models.utils.inducing_point_allocators import InducingPointAllocator
from gpytorch.kernels import Kernel
from gpytorch.likelihoods import Likelihood
from gpytorch.means import Mean
from gpytorch.mlls import VariationalELBO
from gpytorch.variational import (
    VariationalStrategy,
    _VariationalDistribution,
    _VariationalStrategy,
)
from torch import Tensor

from robotorchan.models.base import (
    ContinuousKernelFactory,
    ModelTrainingMixin,
    RawDataMixin,
    make_mixed_covar_module,
    normalize_feature_dims,
)


class SingleTaskVariationalGP(
    RawDataMixin,
    ModelTrainingMixin,
    BoTorchSingleTaskVariationalGP,
):
    """BoTorch ``SingleTaskVariationalGP`` with robotorchan conveniences.

    Predictive behavior, inducing-point allocation, variational strategy, and
    transforms are delegated to BoTorch. robotorchan adds raw-data retention
    and a ``VariationalELBO`` factory.
    """

    supports_fit = True
    supports_mll = True

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor | None = None,
        likelihood: Likelihood | None = None,
        num_outputs: int = 1,
        learn_inducing_points: bool = True,
        covar_module: Kernel | None = None,
        mean_module: Mean | None = None,
        variational_distribution: _VariationalDistribution | None = None,
        variational_strategy: type[_VariationalStrategy] = VariationalStrategy,
        inducing_points: Tensor | int | None = None,
        inducing_point_allocator: InducingPointAllocator | None = None,
        outcome_transform: OutcomeTransform | None = None,
        input_transform: InputTransform | None = None,
    ) -> None:
        """Initialize the variational GP while retaining caller raw tensors."""
        raw_train_X = train_X.detach().clone()
        raw_train_Y = None if train_Y is None else train_Y.detach().clone()

        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            likelihood=likelihood,
            num_outputs=num_outputs,
            learn_inducing_points=learn_inducing_points,
            covar_module=covar_module,
            mean_module=mean_module,
            variational_distribution=variational_distribution,
            variational_strategy=variational_strategy,
            inducing_points=inducing_points,
            inducing_point_allocator=inducing_point_allocator,
            outcome_transform=outcome_transform,
            input_transform=input_transform,
        )
        self._store_raw_tensor("train_X", raw_train_X, owned_snapshot=True)
        self._store_raw_tensor("train_Y", raw_train_Y, owned_snapshot=True)
        self._store_raw_tensor("train_Yvar", None)

    @property
    def raw_train_X(self) -> Tensor:
        """Caller-supplied training inputs before input transforms."""
        value = self._get_raw_tensor("train_X")
        if value is None:  # pragma: no cover - guarded by constructor contract
            raise RuntimeError("raw_train_X was unexpectedly stored as None.")
        return value

    @property
    def raw_train_Y(self) -> Tensor | None:
        """Caller-supplied training outcomes, if provided."""
        return self._get_raw_tensor("train_Y")

    @property
    def raw_train_Yvar(self) -> None:
        """Return ``None`` because the upstream constructor has no train_Yvar."""
        return None

    def _variational_training_data(self) -> tuple[Tensor, Tensor | None]:
        """Return inputs in the model's training representation and aligned targets."""
        x, y = self.raw_train_X, self.raw_train_Y
        if y is None:
            return x, y
        # The inner variational GP consumes model-space tensors. Use the
        # fitted transforms without relearning statistics on minibatches.
        input_transform = getattr(self, "input_transform", None)
        outcome_transform = getattr(self, "outcome_transform", None)
        with torch.no_grad():
            if input_transform is not None:
                was_training = input_transform.training
                input_transform.eval()
                try:
                    x = input_transform.preprocess_transform(x)
                finally:
                    input_transform.train(was_training)
            if outcome_transform is not None:
                was_training = outcome_transform.training
                outcome_transform.eval()
                try:
                    y, _ = outcome_transform(y, X=x)
                finally:
                    outcome_transform.train(was_training)
        return x, y

    def fit(
        self,
        *,
        epochs: int = 60,
        lr: float = 0.03,
        batch_size: int | None = None,
    ) -> None:
        """Train the variational ELBO with Adam on stored observations.

        The full observation count is retained in the ELBO even when using
        minibatches, which index the observation axis. Independent model-batch
        ELBOs are summed. Nonfinite losses or gradients raise before the next
        optimizer step; previously completed steps are not rolled back. This is
        distinct from exact-GP MLL optimization.
        """
        train_X, train_Y = self._variational_training_data()
        if train_Y is None:
            raise ValueError("fit() requires train_Y at construction.")
        if isinstance(epochs, bool) or not isinstance(epochs, Integral) or epochs < 1:
            raise ValueError("epochs must be a positive integer.")
        if isinstance(lr, bool) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be positive and finite.")
        # Classifiers can supply scalar labels [..., n], while regression
        # supplies [..., n, m]. Normalize only the missing output dimension.
        if train_Y.shape == train_X.shape[:-1]:
            train_Y = train_Y.unsqueeze(-1)
        if train_Y.ndim != train_X.ndim or train_Y.shape[:-1] != train_X.shape[:-1]:
            raise ValueError("Training inputs and targets must share batch and observation axes.")
        n = train_X.shape[-2]
        if batch_size is None:
            batch_size = n
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if n < 1 or not torch.isfinite(train_X).all() or not torch.isfinite(train_Y).all():
            raise ValueError("fit() requires nonempty, finite transformed training data.")

        was_training = self.training
        likelihood_was_training = self.likelihood.training
        self.train()
        self.likelihood.train()
        try:
            optimizer = torch.optim.Adam(self.parameters(), lr=lr)
            mll = self.make_mll(num_data=n)
            for _ in range(epochs):
                # The observation axis is -2, including independent model batches.
                for indices in torch.randperm(n, device=train_X.device).split(batch_size):
                    batch_X = train_X.index_select(-2, indices)
                    batch_Y = train_Y.index_select(-2, indices)
                    optimizer.zero_grad()
                    output = self.model(batch_X)
                    loss = -mll(output, batch_Y.squeeze(-1)).sum()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite variational ELBO loss.")
                    loss.backward()
                    if any(
                        parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                        for parameter in self.parameters()
                    ):
                        optimizer.zero_grad()
                        raise FloatingPointError("Nonfinite variational ELBO gradient.")
                    optimizer.step()
        except Exception:
            self.train(was_training)
            self.likelihood.train(likelihood_was_training)
            raise
        self.eval()
        self.likelihood.eval()

    def make_mll(self, num_data: int | None = None) -> VariationalELBO:
        """Construct the variational evidence lower bound.

        Args:
            num_data: Total number of observations represented by the ELBO. If
                omitted, use the number of rows in ``raw_train_X``. Supply this
                explicitly when ``train_X`` is only a minibatch or subset of a
                larger training data set.

        Raises:
            ValueError: If ``num_data`` is not positive.
        """
        if num_data is None:
            num_data = self.raw_train_X.shape[-2]
        if isinstance(num_data, bool) or not isinstance(num_data, Integral) or num_data < 1:
            raise ValueError("num_data must be positive and integer-valued.")
        return VariationalELBO(
            likelihood=self.likelihood,
            model=self.model,
            num_data=num_data,
        )


class MixedSingleTaskVariationalGP(SingleTaskVariationalGP):
    """Variational GP with native categorical covariance on raw mixed inputs."""

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor | None = None,
        *,
        cat_dims: list[int],
        likelihood: Likelihood | None = None,
        num_outputs: int = 1,
        learn_inducing_points: bool = False,
        cont_kernel_factory: ContinuousKernelFactory | None = None,
        mean_module: Mean | None = None,
        variational_distribution: _VariationalDistribution | None = None,
        variational_strategy: type[_VariationalStrategy] = VariationalStrategy,
        inducing_points: Tensor | int | None = None,
        inducing_point_allocator: InducingPointAllocator | None = None,
        outcome_transform: OutcomeTransform | None = None,
        input_transform: InputTransform | None = None,
    ) -> None:
        """Initialize a mixed-input variational GP."""
        input_dim = train_X.shape[-1]
        normalized_cat_dims = normalize_feature_dims(cat_dims, input_dim, name="cat_dims")
        covar_module = make_mixed_covar_module(
            input_dim=input_dim,
            cat_dims=normalized_cat_dims,
            batch_shape=train_X.shape[:-2],
            cont_kernel_factory=cont_kernel_factory,
        )
        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            likelihood=likelihood,
            num_outputs=num_outputs,
            learn_inducing_points=learn_inducing_points,
            covar_module=covar_module,
            mean_module=mean_module,
            variational_distribution=variational_distribution,
            variational_strategy=variational_strategy,
            inducing_points=inducing_points,
            inducing_point_allocator=inducing_point_allocator,
            outcome_transform=outcome_transform,
            input_transform=input_transform,
        )
        self.cat_dims = tuple(normalized_cat_dims)
