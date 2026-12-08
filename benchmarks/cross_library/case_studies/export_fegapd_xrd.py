"""Export a fixed 2-theta window from the public NIST CAMEO Fe-Ga-Pd archive."""

from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

CAMEO_SHA256 = "4e1633fdda8dd70e8244b0af1e19d368b1ed2770cf6d808212bbc18fa97d47e7"
CAMEO_DATA = "CAMEO_NComm-master/data"


def export_window(archive: Path, output: Path) -> str:
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != CAMEO_SHA256:
        raise ValueError("The NIST CAMEO archive SHA-256 does not match the published digest.")
    with ZipFile(BytesIO(raw)) as source:
        with source.open(f"{CAMEO_DATA}/FeGaPd_CMP.txt") as stream:
            compositions = np.loadtxt(stream, skiprows=1)
        with source.open(f"{CAMEO_DATA}/FeGaPd_XRD.txt") as stream:
            angles, *patterns = np.loadtxt(stream, delimiter=",")
    keep = (angles >= 43.8) & (angles <= 45.6)
    table = pd.DataFrame(compositions, columns=["Fe", "Ga", "Pd"])
    table.insert(0, "sample_id", np.arange(1, len(table) + 1))
    spectra = pd.DataFrame(
        np.asarray(patterns)[:, keep], columns=[f"{x:.2f}" for x in angles[keep]]
    )
    csv = (
        pd.concat([table, spectra], axis=1)
        .to_csv(index=False, float_format="%.10g", lineterminator="\n")
        .encode()
    )
    with (
        output.open("wb") as stream,
        gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as compressed,
    ):
        compressed.write(csv)
    return sha256(csv).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to the original CAMEO_NComm-master ZIP.")
    parser.add_argument("output", type=Path, help="Path to the output .csv.gz.")
    args = parser.parse_args()
    print(f"Uncompressed CSV SHA-256: {export_window(args.archive, args.output)}")


if __name__ == "__main__":
    main()
