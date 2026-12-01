"""Read the measured candidate catalogs shipped with the material notebooks."""

from __future__ import annotations

import gzip
import hashlib
import json
from io import BytesIO
from pathlib import Path

import pandas as pd


def load_material_case(
    folder: Path, case: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict]:
    """Return measured inputs, hidden outcomes, source-row labels, and provenance."""
    manifest = json.loads((folder / "material-catalogs.json").read_text(encoding="utf-8"))
    spec = manifest[case]
    raw = gzip.decompress((folder / spec["file"]).read_bytes())
    if hashlib.sha256(raw).hexdigest() != spec["csv_sha256"]:
        raise ValueError(f"Catalog checksum does not match for {case}.")
    table = pd.read_csv(BytesIO(raw), float_precision="round_trip", dtype={"source_rows": str})
    table.index.name = "candidate_id"
    if len(table) != spec["candidates"]:
        raise ValueError(f"Wrong catalog size for {case}.")
    source_rows = (
        table.pop("source_rows")
        if "source_rows" in table
        else pd.Series(index=table.index, dtype="string")
    )
    outcomes = table[spec["outcomes"]]
    inputs = table.drop(columns=spec["outcomes"])
    return inputs, outcomes, source_rows, spec
