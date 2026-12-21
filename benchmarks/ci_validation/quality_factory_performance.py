"""Compare repeated built-in constructor discovery with cached lookup."""

import json
import statistics
from collections.abc import Callable
from time import perf_counter

from robotorchan.acquisition.factory import _constructors, get_acquisition_class
from robotorchan.models.factory import _factory_constructors, get_model_class


def measure(discover: Callable, resolve: Callable, name: str) -> dict:
    # Warm imports outside timing; compare equivalent constructor resolution.
    expected = resolve(name)
    discovery = discover.__wrapped__
    assert discovery()[name] is expected
    repeats = 25
    lookups = 100
    cold = []
    warm = []
    for _ in range(repeats):
        start = perf_counter()
        for _ in range(lookups):
            discovery()[name]
        cold.append((perf_counter() - start) / lookups)
        start = perf_counter()
        for _ in range(lookups):
            resolve(name)
        warm.append((perf_counter() - start) / lookups)
    return {
        "name": name,
        "repeats": repeats,
        "lookups_per_repeat": lookups,
        "uncached_discovery_seconds": cold,
        "cached_lookup_seconds": warm,
        "uncached_median_seconds": statistics.median(cold),
        "cached_median_seconds": statistics.median(warm),
    }


def main() -> None:
    rows = [
        measure(_factory_constructors, get_model_class, "SingleTaskGP"),
        measure(_constructors, get_acquisition_class, "qLogExpectedImprovement"),
    ]
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
