"""Power-likelihood training for scalar temporal variational GPs."""

import math
from copy import deepcopy

import torch
from gpytorch.mlls import VariationalELBO
from torch import Tensor

from robotorchan.models.standard.variational import SingleTaskVariationalGP
from robotorchan.temporal.online import temporal_forgetting_weights, temporal_window_indices


class WeightedVariationalELBO(VariationalELBO):
    """Normalized weighted ELBO with native KL and registered prior terms.

    Uniform minibatches estimate the weighted likelihood sum divided by
    the retained observation count, not by the sum of weights. The KL
    and parameter priors therefore retain their original relative scale.
    """

    def forward(self, output, target, *, weights: Tensor, **kwargs) -> Tensor:
        if weights.shape != target.shape:
            raise ValueError("weights must match scalar targets")
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("weights must be finite and nonnegative")
        terms = self.likelihood.expected_log_prob(target, output, **kwargs)
        if terms.shape != weights.shape:
            raise ValueError("Only scalar unbatched likelihood terms are supported")
        correction = ((weights - 1) * terms).mean()
        return super().forward(output, target, **kwargs) + correction


def fit_temporal_weighted_svgp(
    model: SingleTaskVariationalGP,
    X: Tensor,
    Y: Tensor,
    *,
    as_of: float,
    half_life: float,
    time_dim: int = 0,
    max_count: int | None = None,
    max_age: float | None = None,
    min_weight: float = 1e-6,
    epochs: int = 20,
    lr: float = 0.03,
    batch_size: int | None = None,
) -> SingleTaskVariationalGP:
    """Return a warm-started GP fitted to retained, time-weighted observations.

    The original model is unchanged. Gaussian noise can be learned because
    the entire expected log likelihood, including its normalization term,
    is weighted. Input and outcome transforms are not supported here.
    """
    if (
        model.num_outputs != 1
        or getattr(model, "input_transform", None) is not None
        or getattr(model, "outcome_transform", None) is not None
    ):
        raise ValueError("Expected a scalar untransformed variational GP")
    if X.ndim != 2 or X.shape[-1] != model.raw_train_X.shape[-1]:
        raise ValueError("Replay input dimension mismatch")
    if Y.shape != (len(X), 1) or not 0 <= time_dim < X.shape[-1]:
        raise ValueError("Expected scalar outcomes and a valid time dimension")
    if any(
        t.dtype != model.raw_train_X.dtype or t.device != model.raw_train_X.device for t in (X, Y)
    ):
        raise ValueError("Replay tensors must match model dtype and device")
    if time_dim in getattr(model, "cat_dims", ()):
        raise ValueError("Time dimension must not be categorical")
    if not 0 < min_weight <= 1 or epochs < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid weight threshold or optimization settings")
    times = X[:, time_dim]
    weights = temporal_forgetting_weights(times, as_of=as_of, half_life=half_life)
    indices = temporal_window_indices(times, as_of=as_of, max_count=max_count, max_age=max_age)
    indices = indices[weights[indices] >= min_weight]
    if not len(indices):
        raise ValueError("No retained observations with sufficient weight")
    X, Y, weights = X[indices], Y[indices], weights[indices]
    if not torch.isfinite(X).all() or not torch.isfinite(Y).all():
        raise ValueError("Retained observations must be finite")
    n = len(X)
    batch_size = n if batch_size is None else batch_size
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    updated = deepcopy(model)
    updated._store_raw_tensor("train_X", X)
    updated._store_raw_tensor("train_Y", Y)
    updated.train()
    parameters = [p for p in updated.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("Weighted training requires trainable parameters")
    optimizer = torch.optim.Adam(parameters, lr=lr)
    mll = WeightedVariationalELBO(updated.likelihood, updated.model, num_data=n)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, Y, weights), batch_size=batch_size, shuffle=True
    )
    for _ in range(epochs):
        for batch_x, batch_y, batch_weights in loader:
            optimizer.zero_grad()
            loss = -mll(updated.model(batch_x), batch_y[:, 0], weights=batch_weights)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite weighted variational objective")
            loss.backward()
            optimizer.step()
    return updated.eval()
