"""Check masked replay bookkeeping and the cost paid for each acquisition."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from examples.notebooks.case_studies._shared.partial_measurements import (  # noqa: E402
    PartialMeasurements,
)


def test_each_output_is_read_once_and_only_when_requested():
    seen_requests = []
    values = torch.tensor([[990.0, 8.5], [1025.0, 11.5]], dtype=torch.double)

    def measure(i, mask):
        seen_requests.append((i, mask))
        return tuple(values[i, torch.tensor(mask)].tolist())

    replay = PartialMeasurements(torch.empty_like(values), (3, 1), 4, measure)
    assert replay.observe(0, (False, True)) == (8.5,)
    assert replay.seen.tolist() == [[False, True], [False, False]]
    assert replay.history[0]["values"] == [None, 8.5]
    assert replay.ledger.remaining == 3
    with pytest.raises(ValueError, match="already"):
        replay.observe(0, (True, True))
    with pytest.raises(ValueError, match="budget"):
        replay.observe(1, (True, True))
    assert seen_requests == [(0, (False, True))]

    assert replay.observe(0, (True, False)) == (990.0,)
    assert replay.seen.all(dim=1).tolist() == [True, False]
    assert replay.history[1]["values"] == [990.0, None]
    assert replay.ledger.exhausted


def test_invalid_measurement_leaves_outputs_and_spending_unchanged():
    observations = iter([(3.0, 4.0), (float("inf"),), (42.0,)])
    replay = PartialMeasurements(
        torch.empty(2, 2, dtype=torch.double), (1, 1), 2, lambda *_: next(observations)
    )
    with pytest.raises(ValueError, match="at least one"):
        replay.observe(1, (False, False))
    with pytest.raises(ValueError, match="finite"):
        replay.observe(1, (True, False))
    with pytest.raises(ValueError, match="finite"):
        replay.observe(1, (True, False))
    assert not replay.seen.any()
    assert replay.ledger.spent == 0
    assert not replay.history
    assert replay.observe(1, (True, False)) == (42.0,)
    assert replay.ledger.spent == 1
