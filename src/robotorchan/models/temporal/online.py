"""Online GP updates using native conditioning and variational training."""

from copy import deepcopy

import torch
from torch import Tensor

from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.models.standard.variational import SingleTaskVariationalGP


def condition_temporal_gp(
    model: SingleTaskGP | MixedSingleTaskGP,
    X: Tensor,
    Y: Tensor,
    *,
    noise: Tensor | None = None,
):
    """Return a new fixed-parameter GP conditioned on actual observations.

    The original model is not updated. Native outcome transforms and noise
    conventions apply. Raw data snapshots remain constructor provenance.
    For fixed-noise models, noise is in original outcome units.
    """
    if type(model) not in (SingleTaskGP, MixedSingleTaskGP):
        raise TypeError("Expected a standard exact or mixed GP")
    if X.ndim != 2 or Y.shape != (X.shape[0], model.num_outputs) or not len(X):
        raise ValueError("Expected aligned nonempty X and Y matrices")
    if X.shape[-1] != model.raw_train_X.shape[-1]:
        raise ValueError("Input dimension mismatch")
    if (model.raw_train_Yvar is None) != (noise is None):
        raise ValueError("Noise specification must match the original model")
    if noise is not None and (
        noise.shape != Y.shape or not torch.isfinite(noise).all() or (noise <= 0).any()
    ):
        raise ValueError("noise must be positive, finite and aligned with Y")
    if not torch.isfinite(X).all() or not torch.isfinite(Y).all():
        raise ValueError("Observations must be finite")
    if any(
        t.dtype != model.raw_train_X.dtype or t.device != model.raw_train_X.device for t in (X, Y)
    ):
        raise ValueError("Observations must match model dtype and device")
    if model.training:
        raise ValueError("Conditioning requires an evaluation-mode model")
    with torch.no_grad():
        model.posterior(X)
        kwargs = {} if noise is None else {"noise": noise}
        updated = model.condition_on_observations(X=X, Y=Y, **kwargs)
    return updated.eval()


def continue_temporal_svgp(
    model: SingleTaskVariationalGP,
    X: Tensor,
    Y: Tensor,
    *,
    epochs: int = 20,
    lr: float = 0.03,
    batch_size: int | None = None,
) -> SingleTaskVariationalGP:
    """Warm-start an SVGP using caller-supplied complete retained replay data.

    X and Y are the full data selected for the next ELBO, not just new rows.
    The previous variational distribution, inducing locations and model
    parameters initialize the next optimization. This is not streaming
    variational Bayes with a posterior-to-prior correction.
    """
    if (
        model.num_outputs != 1
        or getattr(model, "input_transform", None) is not None
        or getattr(model, "outcome_transform", None) is not None
    ):
        raise ValueError("Replay continuation supports scalar, untransformed SVGPs")
    if X.ndim != 2 or X.shape[-1] != model.raw_train_X.shape[-1]:
        raise ValueError("Expected replay inputs with the original input dimension")
    if Y.shape != (len(X), 1) or not len(X):
        raise ValueError("Expected aligned nonempty scalar replay outcomes")
    if not torch.isfinite(X).all() or not torch.isfinite(Y).all():
        raise ValueError("Replay observations must be finite")
    if any(
        t.dtype != model.raw_train_X.dtype or t.device != model.raw_train_X.device
        for t in (X, Y)
    ):
        raise ValueError("Replay tensors must match model dtype and device")
    # Preserve fixed inducing locations and other intentionally frozen parameters.
    updated = deepcopy(model)
    updated.train()
    if not any(parameter.requires_grad for parameter in updated.parameters()):
        raise ValueError("Replay continuation requires trainable model parameters")
    updated._store_raw_tensor("train_X", X)
    updated._store_raw_tensor("train_Y", Y)
    updated.fit(epochs=epochs, lr=lr, batch_size=batch_size)
    return updated
