"""Pairwise preference GP wrapper with robotorchan model conventions."""

from __future__ import annotations

from typing import Any

from botorch.fit import fit_gpytorch_mll
from botorch.models import PairwiseGP as BoTorchPairwiseGP
from botorch.models.likelihoods.pairwise import PairwiseLikelihood
from botorch.models.pairwise_gp import PairwiseLaplaceMarginalLogLikelihood
from botorch.models.transforms.input import InputTransform
from gpytorch.kernels import ScaleKernel
from torch import Tensor

from robotorchan.models.base import (
    ModelTrainingMixin,
    RawDataMixin,
    make_mixed_covar_module,
)


class PairwiseGP(RawDataMixin, ModelTrainingMixin, BoTorchPairwiseGP):
    """BoTorch ``PairwiseGP`` with robotorchan preference-model conventions.

    Predictive behavior, Laplace approximation, duplicate consolidation,
    conditioning, and transforms are delegated to BoTorch. robotorchan only
    adds retention of caller-supplied preference data and ``make_mll()``.
    """

    supports_fit = True
    supports_mll = True

    def __init__(
        self,
        datapoints: Tensor | None,
        comparisons: Tensor | None,
        likelihood: PairwiseLikelihood | None = None,
        covar_module: ScaleKernel | None = None,
        input_transform: InputTransform | None = None,
        *,
        jitter: float = 1e-6,
        xtol: float | None = None,
        consolidate_rtol: float = 0.0,
        consolidate_atol: float = 1e-4,
        maxfev: int | None = None,
    ) -> None:
        """Initialize the preference model while retaining caller raw tensors."""
        raw_datapoints = None if datapoints is None else datapoints.detach().clone()
        raw_comparisons = None if comparisons is None else comparisons.detach().clone()

        super().__init__(
            datapoints=datapoints,
            comparisons=comparisons,
            likelihood=likelihood,
            covar_module=covar_module,
            input_transform=input_transform,
            jitter=jitter,
            xtol=xtol,
            consolidate_rtol=consolidate_rtol,
            consolidate_atol=consolidate_atol,
            maxfev=maxfev,
        )
        self._store_raw_tensor("datapoints", raw_datapoints, owned_snapshot=True)
        self._store_raw_tensor("comparisons", raw_comparisons, owned_snapshot=True)

    @property
    def raw_datapoints(self) -> Tensor | None:
        """Caller-supplied preference datapoints before preprocessing."""
        return self._get_raw_tensor("datapoints")

    @property
    def raw_comparisons(self) -> Tensor | None:
        """Caller-supplied pairwise comparisons before consolidation."""
        return self._get_raw_tensor("comparisons")

    def fit(self, *, optimizer_kwargs: dict[str, Any] | None = None) -> None:
        """Fit the pairwise Laplace MLL with BoTorch's native optimizer.

        Allow up to 100 line-search steps per L-BFGS-B iteration by default.
        Pass ``options={"maxls": ...}`` in ``optimizer_kwargs`` to set a different limit.
        """
        kwargs = dict(optimizer_kwargs or {})
        method = kwargs.get("method", "L-BFGS-B")
        if isinstance(method, str) and method.lower() == "l-bfgs-b":
            kwargs["options"] = {"maxls": 100, **(kwargs.get("options") or {})}
        fit_gpytorch_mll(self.make_mll(), optimizer_kwargs=kwargs)

    def make_mll(self) -> PairwiseLaplaceMarginalLogLikelihood:
        """Construct the Laplace-approximated marginal log likelihood."""
        return PairwiseLaplaceMarginalLogLikelihood(self.likelihood, self)


class MixedPairwiseGP(PairwiseGP):
    """Pairwise preference GP with a native mixed-variable covariance."""

    def __init__(
        self,
        datapoints: Tensor,
        comparisons: Tensor,
        cat_dims: list[int],
        likelihood: PairwiseLikelihood | None = None,
        input_transform: InputTransform | None = None,
        *,
        jitter: float = 1e-6,
        xtol: float | None = None,
        consolidate_rtol: float = 0.0,
        consolidate_atol: float = 1e-4,
        maxfev: int | None = None,
    ) -> None:
        """Construct a mixed kernel and delegate preference inference to BoTorch."""
        covar_module = ScaleKernel(
            make_mixed_covar_module(
                input_dim=datapoints.shape[-1],
                cat_dims=cat_dims,
            )
        )
        super().__init__(
            datapoints=datapoints,
            comparisons=comparisons,
            likelihood=likelihood,
            covar_module=covar_module,
            input_transform=input_transform,
            jitter=jitter,
            xtol=xtol,
            consolidate_rtol=consolidate_rtol,
            consolidate_atol=consolidate_atol,
            maxfev=maxfev,
        )
        self.cat_dims = tuple(cat_dims)
