"""Prior-guided BO with the piBO iteration-dependent exponent."""

import math

from botorch.acquisition.acquisition import AcquisitionFunction, OneShotAcquisitionFunction
from botorch.acquisition.prior_guided import PriorGuidedAcquisitionFunction
from torch import Tensor
from torch.nn import Module


def make_pibo_acquisition(
    acquisition: AcquisitionFunction,
    prior_module: Module,
    *,
    iteration: int,
    beta: float = 1.0,
    log: bool = False,
    X_pending: Tensor | None = None,
) -> AcquisitionFunction:
    """Apply piBO's beta / iteration weighting to a native acquisition.

    The iteration is positive and supplied by the caller. The prior module
    returns positive finite pointwise weights (or finite log weights in log
    mode) with shape (..., q). Linear acquisitions must be nonnegative.
    Batch support follows the native BoTorch prior-guided acquisition.
    One-shot acquisitions are not supported by this composition.
    """
    if type(iteration) is not int or iteration < 1:
        raise ValueError("iteration must be a positive integer.")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative.")
    if isinstance(acquisition, OneShotAcquisitionFunction):
        raise ValueError("piBO does not support one-shot acquisitions.")
    return PriorGuidedAcquisitionFunction(
        acq_function=acquisition,
        prior_module=prior_module,
        log=log,
        prior_exponent=beta / iteration,
        X_pending=X_pending,
    )
