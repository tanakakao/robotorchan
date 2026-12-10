"""Export observed flank wear and cutting inputs from the NASA Milling archive."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .export_material_case_data import write_catalogs

SOURCE_URL = "https://data.nasa.gov/docs/legacy/mill.zip"
SOURCE_SHA256 = "de9c8685cb0e07b4f39459dc282b49192a3ad660e9577ff99b68dc9994e35d27"


def catalog(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("NASA milling archive checksum does not match.")
    with ZipFile(BytesIO(raw)) as source:
        measurements = loadmat(BytesIO(source.read("mill.mat")), simplify_cells=True)["mill"]
    columns = {
        "case": "series",
        "run": "cut_index",
        "time": "elapsed",
        "DOC": "depth_mm",
        "feed": "feed_mm_per_rev",
        "material": "material_code",
        "VB": "flank_wear_mm",
    }
    table = pd.DataFrame({name: row[key] for key, name in columns.items()} for row in measurements)
    table = table.loc[np.isfinite(table["flank_wear_mm"])].sort_values(["series", "cut_index"])
    if table.duplicated(["series", "cut_index"]).any():
        raise ValueError("Duplicate cutting trials.")
    return (
        "nasa_milling_wear",
        table,
        ["flank_wear_mm"],
        {
            "source_url": SOURCE_URL,
            "source_sha256": SOURCE_SHA256,
            "landing_page": "https://data.nasa.gov/dataset/milling-wear",
            "source_rows": len(measurements),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_catalogs(args.output, [catalog(args.source)], float_format="%.10g")


if __name__ == "__main__":
    main()
