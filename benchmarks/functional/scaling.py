"""Run the functional scaling matrix in fresh processes and preserve failures."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "functional_scaling.py"
SIZES = ((32, 33, 1, 2, 1), (128, 65, 1, 8, 4), (512, 129, 3, 8, 4))


def measure(method, size, timeout):
    params = dict(zip(("n", "m", "c", "rank", "q"), size, strict=True))
    command = [sys.executable, str(EXAMPLE), method]
    if method == "variational":
        command.append("--positive-noise")
    for name, value in params.items():
        command.extend(["--" + name, str(value)])
    try:
        child = subprocess.run(
            command,
            env=dict(os.environ, OMP_NUM_THREADS="1"),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return dict(method=method, **params, failure=f"Timeout after {timeout} s")
    if child.returncode:
        detail = child.stderr.strip().splitlines()
        message = "\n".join(detail[-3:]) if detail else f"Exit status {child.returncode}"
        if detail and detail[-1].startswith("MemoryError: Dense curve covariance needs"):
            return dict(method=method, **params, preflight=detail[-1])
        return dict(method=method, **params, failure=message)
    return json.loads(child.stdout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=None, help="Optional seconds per run")
    args = parser.parse_args()
    results = []
    for size in SIZES:
        for method in ("exact", "variational", "basis", "structured"):
            row = measure(method, size, args.timeout)
            results.append(row)
            print(row, flush=True)
            args.output.write_text(
                json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    if any("failure" in row for row in results):
        sys.exit(1)
