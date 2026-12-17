"""Cost and delay adjustment for nonnegative temporal learning utilities."""

import math
from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor


class TemporalCostAwareAcquisition(AcquisitionFunction):
    """Discount information by arrival delay and divide by total batch cost.

    Cost and delay callbacks return one value per candidate. Batch delay is
    the maximum delay because joint information assumes all labels arrive.
    With log_utility=True, compute the same rate in log space (zero utility
    may be represented by negative infinity). This is a utility-rate heuristic,
    not an asynchronous scheduling solver.
    """

    def __init__(
        self,
        acquisition: AcquisitionFunction,
        *,
        cost: Callable[[Tensor], Tensor],
        delay: Callable[[Tensor], Tensor] | None = None,
        discount_rate: float = 0.0,
        log_utility: bool = False,
    ) -> None:
        super().__init__(model=acquisition.model)
        if not math.isfinite(discount_rate) or discount_rate < 0:
            raise ValueError("Discount rate must be finite and nonnegative")
        self.acquisition = acquisition
        self.cost = cost
        self.delay = delay
        self.discount_rate = discount_rate
        self.log_utility = log_utility

    def forward(self, X: Tensor) -> Tensor:
        cost = self.cost(X)
        delay = torch.zeros_like(cost) if self.delay is None else self.delay(X)
        for values in (cost, delay):
            if (
                values.shape != X.shape[:-1]
                or values.dtype != X.dtype
                or values.device != X.device
                or not torch.isfinite(values).all()
            ):
                raise ValueError("Cost and delay must be finite aligned point values")
        if (cost <= 0).any() or (delay < 0).any():
            raise ValueError("Costs must be positive and delays nonnegative")
        utility = self.acquisition(X)
        log_rate = -self.discount_rate * delay.amax(dim=-1) - cost.log().logsumexp(dim=-1)
        if self.log_utility:
            if torch.isnan(utility).any() or torch.isposinf(utility).any():
                raise ValueError(
                    "Expected log nonnegative utility without NaN or positive infinity"
                )
            return utility + log_rate
        if not torch.isfinite(utility).all() or (utility < 0).any():
            raise ValueError("Expected finite nonnegative learning utility")
        # Work in log space so an overflowing cost sum or underflowing
        # discount does not erase a representable positive utility rate.
        positive = utility > 0
        safe_utility = torch.where(positive, utility, 1.0)
        log_value = torch.where(positive, safe_utility.log() + log_rate, 0.0)
        # Preserve the linear derivative at exactly zero utility. Split
        # the rate into two factors to avoid 0 * inf in the forward pass.
        half_rate = torch.exp(torch.where(positive, 0.0, 0.5 * log_rate))
        return torch.where(positive, log_value.exp(), utility * half_rate * half_rate)
