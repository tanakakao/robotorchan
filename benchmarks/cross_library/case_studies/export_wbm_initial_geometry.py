"""Extract geometry descriptors from the unrelaxed WBM structures."""

import argparse
import gzip
import json
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .export_material_case_data import write_catalogs
from .export_wbm_screening import parse_formula

INITIAL_URL = "https://figshare.com/files/53161835"
MIRROR = (
    "https://huggingface.co/datasets/StructureCloud/WBM/resolve/"
    "93c815b6e8180b3e05ec9f7ca26896365cc0673e/raw/wbm-init-structs.jsonl.gz"
)
INITIAL_SHA256 = "98d545172c1ea9060f03f40cace6f8173a4ac06f1ee875ccd963765211519b58"
CANDIDATE_SHA256 = "b856154f3950604166863bde2370c06027e77ed677bd351df3cd0d0808c8760d"


def descriptors(structure, formula):
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    sites = structure["sites"]
    atoms = Atoms(
        symbols=[site["species"][0]["element"] for site in sites],
        scaled_positions=[site["abc"] for site in sites],
        cell=structure["lattice"]["matrix"],
        pbc=True,
    )
    counts = Counter(atoms.get_chemical_symbols())
    expected = parse_formula(formula)
    if counts.keys() != expected.keys() or any(
        not np.isclose(count / len(atoms), expected[el]) for el, count in counts.items()
    ):
        raise ValueError(f"Initial structure composition does not match {formula}.")
    centers, neighbors, distance = neighbor_list("ijd", atoms, 8.0)
    oxygen = atoms.numbers[neighbors] == 8
    nearest, coordination = [], []
    for center in np.flatnonzero(atoms.numbers != 8):
        bonds = distance[(centers == center) & oxygen]
        if not len(bonds) or bonds.min() <= 0:
            raise ValueError(f"Missing oxygen neighbors for {formula}.")
        first = bonds.min()
        nearest.append(first)
        coordination.append(np.count_nonzero(bonds <= 1.25 * first))
    return (
        atoms.get_volume() / len(atoms),
        np.mean(nearest),
        np.std(nearest),
        np.mean(coordination),
        np.std(coordination),
    )


def catalog(initial_path, candidate_path):
    with initial_path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != INITIAL_SHA256:
            raise ValueError("Initial structure archive checksum does not match.")
    if sha256(gzip.decompress(candidate_path.read_bytes())).hexdigest() != CANDIDATE_SHA256:
        raise ValueError("Candidate table checksum does not match.")
    candidates = pd.read_csv(candidate_path, usecols=["material_id", "formula"])
    expected = candidates.set_index("material_id")["formula"].to_dict()
    rows = {}
    with gzip.open(initial_path, "rt") as source:
        for line in source:
            item = json.loads(line)
            key = item["material_id"]
            if key in expected:
                if key in rows:
                    raise ValueError(f"Duplicate initial structure {key}.")
                rows[key] = descriptors(item["initial_structure"], expected[key])
    if set(rows) != set(expected):
        raise ValueError("Missing initial structures.")
    columns = [
        "initial_volume_per_atom_A3",
        "initial_oxygen_distance_mean_A",
        "initial_oxygen_distance_std_A",
        "initial_oxygen_coordination_mean",
        "initial_oxygen_coordination_std",
    ]
    table = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    table = table.loc[candidates["material_id"]].rename_axis("material_id").reset_index()
    return (
        "wbm_initial_geometry",
        table,
        [],
        {
            "source_url": INITIAL_URL,
            "mirror_url": MIRROR,
            "source_sha256": INITIAL_SHA256,
            "source_md5": "b809f101dd42a745ec2baabe7eb16f11",
            "candidate_csv_sha256": CANDIDATE_SHA256,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-structures", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_catalogs(
        args.output, [catalog(args.initial_structures, args.candidates)], float_format="%.10g"
    )


if __name__ == "__main__":
    main()
