"""Export the verified finite catalogs used by the material case study notebooks."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from .materials_comparison import ELEMENTS, SOURCES, source_file, supercon_data, titanium_data
from .real_data_learning_comparison import descriptor_table


def measured_table(data, inputs, outcomes):
    x, y, rows, source_count = data
    table = pd.DataFrame(x, columns=inputs)
    table[list(outcomes)] = y
    table["source_rows"] = [";".join(map(str, group)) for group in rows]
    return table, source_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    supercon = source_file("supercon", args.data_dir)
    titanium = source_file("titanium", args.data_dir)
    composition, compositions = measured_table(
        supercon_data(supercon), ELEMENTS, ("critical_temp",)
    )
    titanium_table, titanium_count = measured_table(
        titanium_data(titanium),
        ("laser_power_W", "scan_speed_mm_per_s"),
        ("tensile_strength_MPa", "mean_roughness_um"),
    )
    descriptors = descriptor_table(supercon)
    catalogs = (
        ("supercon", "supercon", composition, ["critical_temp"], compositions),
        (
            "titanium",
            "titanium",
            titanium_table,
            ["tensile_strength_MPa", "mean_roughness_um"],
            titanium_count,
        ),
        ("descriptors", "supercon", descriptors, ["critical_temp"], 21263),
    )

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for case, source, table, outcomes, source_count in catalogs:
        raw = table.to_csv(index=False, lineterminator="\n").encode()
        filename = f"{case}-catalog.csv.gz"
        with (
            (args.output / filename).open("wb") as file,
            gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as archive,
        ):
            archive.write(raw)
        manifest[case] = {
            "file": filename,
            "csv_sha256": hashlib.sha256(raw).hexdigest(),
            "source_url": SOURCES[source][1],
            "source_sha256": SOURCES[source][2],
            "source_rows": source_count,
            "candidates": len(table),
            "outcomes": outcomes,
        }
    (args.output / "material-catalogs.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
