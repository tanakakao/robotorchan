"""Export reproducible static configuration coverage and signature evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robotorchan.discovery import configuration_coverage, configuration_parameter_audit

KINDS = ("model", "acquisition", "optimizer", "search_strategy", "model_proposal")


def main() -> None:
    """Record coverage and argument differences without fitting models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("configuration-audit.json"))
    args = parser.parse_args()
    reports = {}
    for kind in KINDS:
        coverage = configuration_coverage(kind)
        parameters = [configuration_parameter_audit(kind, name) for name in coverage["direct"]]
        reports[kind] = {"coverage": coverage, "parameters": parameters}
        print(
            f"{kind}: {coverage['direct_count']}/{coverage['total_identifiers']} direct; "
            f"{len(coverage['alias_only'])} alias-only; "
            f"{len(coverage['base_class_only'])} base-class-only; "
            f"{len(coverage['unverified'])} unverified; "
            f"{len(coverage['import_unavailable'])} import-unavailable"
        )
        for status in ("base_class_only", "unverified", "import_unavailable", "configuration_only"):
            for name in coverage[status]:
                print(f"  {status.upper()} {kind}: {name}")
        for row in parameters:
            if row["config_only"] or row["native_required_only"]:
                print(
                    f"  REVIEW {row['name']}: config_only={row['config_only']}, "
                    f"native_required_only={row['native_required_only']}"
                )
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
