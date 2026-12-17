"""Report static training and candidate-generation evidence for each notebook.

Evidence flags are not execution results and must not be used as pass/fail claims.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "examples/notebooks"
BENCHMARK_NOTEBOOK_DIR = ROOT / "benchmarks/notebooks"
FIELDS = [
    "notebook",
    "parseable_code_cells",
    "invalid_code_cells",
    "model_fit_calls",
    "native_fit_calls",
    "posterior_calls",
    "acquisition_mentions",
    "optimizer_calls",
    "candidate_mentions",
    "execution",
]
API_REVIEW_FIELDS = [
    "literal_factory_calls",
    "dynamic_factory_calls",
    "botorch_optimizer_imports",
    "robotorchan_optimizer_imports",
    "mixed_native_calls",
    "mixed_direct_calls",
    "mixed_space_calls",
    "bounds_with_variable_space_calls",
]


def calls_in(source: str) -> set[str]:
    tree = ast.parse(source)
    calls = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            calls.add(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            calls.add(node.func.attr)
    return calls


def api_review(source: str) -> dict[str, int]:
    """Find review candidates, not violations; native and factory routes may be intentional."""
    counts = dict.fromkeys(API_REVIEW_FIELDS, 0)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "botorch.optim" or module.startswith("botorch.optim."):
                key = "botorch_optimizer_imports"
            elif module == "robotorchan.optim" or module.startswith("robotorchan.optim."):
                key = "robotorchan_optimizer_imports"
            else:
                continue
            counts[key] += sum(alias.name.startswith("optimize_acqf") for alias in node.names)
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            name = node.func.attr
        else:
            continue
        keywords = {item.arg: item.value for item in node.keywords}
        if name in {
            "create_model",
            "create_acquisition",
            "create_optimizer",
            "create_search_strategy",
        }:
            first = node.args[0] if node.args else keywords.get("name")
            key = (
                "literal_factory_calls"
                if isinstance(first, ast.Constant) and isinstance(first.value, str)
                else "dynamic_factory_calls"
            )
            counts[key] += 1
        if name == "optimize_acqf_mixed":
            counts["mixed_native_calls"] += 1
        if name == "optimize_acqf":
            if {"integer_dims", "categorical_values"} & keywords.keys():
                counts["mixed_direct_calls"] += 1
            if "variable_space" in keywords:
                counts["mixed_space_calls"] += 1
                if len(node.args) >= 2 or "bounds" in keywords:
                    counts["bounds_with_variable_space_calls"] += 1
    return counts


def audit(path: Path, *, review_api: bool = False) -> dict[str, str]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    sources = []
    parsed = 0
    invalid = 0
    calls = set()
    review = dict.fromkeys(API_REVIEW_FIELDS, 0)
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        source = "".join(source) if isinstance(source, list) else source
        sources.append(source)
        try:
            calls.update(calls_in(source))
            if review_api:
                for key, count in api_review(source).items():
                    review[key] += count
            parsed += 1
        except SyntaxError:
            invalid += 1
    text = "\n".join(sources)
    row = {
        "notebook": path.relative_to(ROOT).as_posix() if review_api else path.name,
        "parseable_code_cells": str(parsed),
        "invalid_code_cells": str(invalid),
        "model_fit_calls": str("fit" in calls).lower(),
        "native_fit_calls": str(
            bool(calls & {"fit_gpytorch_mll", "fit_fully_bayesian_model_nuts"})
        ).lower(),
        "posterior_calls": str("posterior" in calls).lower(),
        "acquisition_mentions": str(
            any(token in text for token in ("Acquisition", "ExpectedImprovement", "qLog"))
        ).lower(),
        "optimizer_calls": str(
            bool(calls & {"optimize_acqf", "optimize_acqf_mixed", "optimize_acqf_discrete"})
        ).lower(),
        "candidate_mentions": str("candidate" in text.lower()).lower(),
        "execution": "unverified",
    }
    if review_api:
        row.update({key: str(value) for key, value in review.items()})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "notebook-pipeline-evidence.csv",
    )
    parser.add_argument("--api-review", action="store_true")
    args = parser.parse_args()
    paths = list(NOTEBOOK_DIR.rglob("*.ipynb"))
    if args.api_review:
        paths.extend(BENCHMARK_NOTEBOOK_DIR.rglob("*.ipynb"))
    rows = [audit(path, review_api=args.api_review) for path in sorted(paths)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        fields = FIELDS + API_REVIEW_FIELDS if args.api_review else FIELDS
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Notebooks inspected: {len(rows)}")
    invalid_count = sum(int(row["invalid_code_cells"]) > 0 for row in rows)
    print(f"Notebooks with invalid Python code cells: {invalid_count}")
    for field in (
        "model_fit_calls",
        "native_fit_calls",
        "posterior_calls",
        "acquisition_mentions",
        "optimizer_calls",
        "candidate_mentions",
    ):
        missing = [row["notebook"] for row in rows if row[field] == "false"]
        print(f"{field}: {len(rows) - len(missing)}/{len(rows)} notebooks")
        if missing:
            print(f"  Missing static evidence: {', '.join(missing)}")
    if args.api_review:
        for field in API_REVIEW_FIELDS:
            count = sum(int(row[field]) for row in rows)
            print(f"{field}: {count} call sites")
            if field in {"literal_factory_calls", "botorch_optimizer_imports"}:
                for row in rows:
                    if int(row[field]):
                        print(f"  {field}: {row['notebook']} ({row[field]})")
        print("Review signals are not violations; inspect the intended workflow before editing.")
    print("These are static signals, not verified end-to-end execution results.")
    print("All execution statuses remain unverified.")


if __name__ == "__main__":
    main()
