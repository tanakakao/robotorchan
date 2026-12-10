"""Join paired JARVIS-DFT band gaps to composition data by JARVIS ID."""

import argparse
import json
from hashlib import file_digest, sha256
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .export_material_case_data import write_catalogs

LEADERBOARD = (
    "https://raw.githubusercontent.com/usnistgov/jarvis_leaderboard/"
    "4f1356e3304d64d28217161b870af68668653911/"
    "jarvis_leaderboard/benchmarks/AI/SinglePropertyPrediction/"
)
OPT_URL = LEADERBOARD + "dft_3d_optb88vdw_bandgap.json.zip"
MBJ_URL = LEADERBOARD + "dft_3d_mbj_bandgap.json.zip"
OPT_SHA256 = "6d9f7f6a7c321497649afa10f11e5e3b17f5ae7de4ff508e5e1ec2ee7cfb59e9"
MBJ_SHA256 = "7aee71bfea2f67e10a9aad4cc6b83636b58e09b46e01c713a82a333e9632fd95"
COMPOSITION_ROOT = (
    "https://huggingface.co/datasets/knc6/diffractgpt_jarvis_dft/resolve/"
    "b086d9e03ee544c7ffb46ea066a3781423d8a6db/data/"
)
COMPOSITION_FILES = {
    "train": (
        COMPOSITION_ROOT + "train-00000-of-00001.parquet",
        "62784a3e4f516a20a424ab865a607845f45365d4c421a372c60cf3e84b1cae81",
    ),
    "test": (
        COMPOSITION_ROOT + "test-00000-of-00001.parquet",
        "1016af848b4b88e9c746ea0f9407d99ae9fd1fc543982249f8a131de7238e9fb",
    ),
}


def verify(path, digest):
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {path.name}.")


def band_gaps(path, digest):
    verify(path, digest)
    with ZipFile(path) as archive:
        payload = json.loads(archive.read(archive.namelist()[0]))
    outcomes = {}
    ambiguous = set()
    for split in payload.values():
        for key, value in split.items():
            if not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                continue
            if key in outcomes and outcomes[key] != value:
                ambiguous.add(key)
            outcomes[key] = float(value)
    return {key: gap for key, gap in outcomes.items() if key not in ambiguous}


def catalog(opt_path, mbj_path, composition_paths):
    from ase.data import atomic_numbers
    from ase.formula import Formula

    opt = band_gaps(opt_path, OPT_SHA256)
    mbj = band_gaps(mbj_path, MBJ_SHA256)
    compositions = []
    for split, path in zip(COMPOSITION_FILES, composition_paths, strict=True):
        verify(path, COMPOSITION_FILES[split][1])
        table = pd.read_parquet(path, columns=["id", "input"])
        table["formula"] = table["input"].str.extract(r"^The chemical formula is: (.+)\.\n")
        compositions.append(table[["id", "formula"]].dropna())
    source = pd.concat(compositions, ignore_index=True).drop_duplicates()
    # Exclude any IDs with contradictory formula strings.
    source = source.drop_duplicates("id", keep=False).set_index("id", verify_integrity=True)
    pairs = set(opt) & set(mbj) & set(source.index)
    ids = sorted(pairs, key=lambda key: sha256(key.encode()).hexdigest())[:384]
    rows = []
    for key in ids:
        formula = source.loc[key, "formula"]
        counts = Formula(formula).count()
        z = np.array([atomic_numbers[element] for element in counts], dtype=float)
        weights = np.array(list(counts.values()), dtype=float)
        weights /= weights.sum()
        mean = np.dot(z, weights)
        rows.append(
            {
                "material_id": key,
                "formula": formula,
                "elements": len(z),
                "atomic_number_mean": mean,
                "atomic_number_std": np.sqrt(np.dot((z - mean) ** 2, weights)),
                "atomic_number_min": z.min(),
                "atomic_number_max": z.max(),
                "oxygen_fraction": weights[z == 8].sum(),
                "opt_gap_eV": opt[key],
                "mbj_gap_eV": mbj[key],
            }
        )
    table = pd.DataFrame(rows).sort_values("material_id")
    if len(table) != 384 or not np.isfinite(table.iloc[:, 2:].to_numpy()).all():
        raise ValueError("Expected a complete paired catalog.")
    return (
        "jarvis_band_gap_fidelity",
        table,
        ["opt_gap_eV", "mbj_gap_eV"],
        {
            "source_url": MBJ_URL,
            "source_sha256": MBJ_SHA256,
            "opt_url": OPT_URL,
            "opt_sha256": OPT_SHA256,
            "composition_files": {
                split: {"url": url, "sha256": digest}
                for split, (url, digest) in COMPOSITION_FILES.items()
            },
            "paired_source_rows": len(pairs),
            "sample_rule": "384 smallest SHA-256 hashes of matched paired JARVIS IDs",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opt", type=Path, required=True)
    parser.add_argument("--mbj", type=Path, required=True)
    parser.add_argument("--composition-train", type=Path, required=True)
    parser.add_argument("--composition-test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_catalogs(
        args.output,
        [catalog(args.opt, args.mbj, [args.composition_train, args.composition_test])],
        float_format="%.10g",
    )


if __name__ == "__main__":
    main()
