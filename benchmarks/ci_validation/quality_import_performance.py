"""Cold import screening in fresh interpreters, without timing thresholds."""

import json
import platform
import subprocess
import sys

_MODULES = (
    "torch",
    "botorch",
    "robotorchan",
    "robotorchan.models",
    "robotorchan.acquisition",
    "robotorchan.optim",
    "robotorchan.study",
    "robotorchan.workflow",
)
_WORKER = """
import importlib
import json
import sys
from time import perf_counter

name = sys.argv[1]
start = perf_counter()
importlib.import_module(name)
elapsed = perf_counter() - start
count = len(sys.modules)
# Read RSS only after the timed import, without importing robotorchan benchmarks.
peak = None
if sys.platform in ("linux", "darwin"):
    import resource
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "linux":
        peak *= 1024
print(json.dumps({"module": name, "seconds": elapsed,
                  "loaded_modules": count, "peak_rss_bytes": peak}))
"""


def main() -> None:
    rows = []
    for module in _MODULES:
        result = subprocess.run(
            [sys.executable, "-c", _WORKER, module],
            check=True,
            capture_output=True,
            text=True,
        )
        rows.append(json.loads(result.stdout))
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": sys.version,
                "repeats": 1,
                "scope": "fresh interpreter import; startup excluded; RSS includes interpreter",
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
