"""Export the verified finite catalogs used by the material case study notebooks."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from .materials_comparison import ELEMENTS, SOURCES, source_file, supercon_data, titanium_data
from .real_data_learning_comparison import descriptor_table

ELECTRONIC_MATERIAL_SOURCES = {
    "dielectric": (
        "dielectric_tensors_and_refractive_indices_v3.json",
        "https://zenodo.org/records/4987552/files/dielectric_tensors_and_refractive_indices_v3.json",
        "6745137b965dfa9692fad0cd8fd623985054cdec8ca1a6c59e09ae2e629aaeb6",
    ),
    "mp_energies": (
        "2023-01-10-mp-energies.csv.gz",
        "https://ndownloader.figshare.com/files/49083124",
        "046814c1c556e0e5c9531df00650c56cb197b2c01ba22695a46efcfb4876a4a8",
    ),
    "p3ht_cnt": (
        "P3HT_dataset.csv",
        "https://raw.githubusercontent.com/PV-Lab/Benchmarking/"
        "7585c517ad88e676c42c6bf24a8ad278e01ddb21/datasets/P3HT_dataset.csv",
        "db33eeb63e3f09ebeb3c1985c14b39e4284668b3ed1fc6a23d17998c21a45dde",
    ),
}
OXIDE_CATIONS = frozenset(
    [
        "Li",
        "Na",
        "K",
        "Rb",
        "Cs",
        "Be",
        "Mg",
        "Ca",
        "Sr",
        "Ba",
        "Al",
        "Ga",
        "In",
        "Si",
        "Ge",
        "Sn",
        "Sc",
        "Y",
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Ti",
        "Zr",
        "Hf",
        "V",
        "Nb",
        "Ta",
        "Cr",
        "Mo",
        "W",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Ag",
        "Zn",
        "Cd",
        "Bi",
        "Sb",
        "Te",
    ]
)


def measured_table(data, inputs, outcomes):
    x, y, rows, source_count = data
    table = pd.DataFrame(x, columns=inputs)
    table[list(outcomes)] = y
    table["source_rows"] = [";".join(map(str, group)) for group in rows]
    return table, source_count


def verified_source(folder, source):
    filename, url, sha256 = ELECTRONIC_MATERIAL_SOURCES[source]
    path = folder / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"Source checksum does not match for {filename}.")
    return path, {"source_url": url, "source_sha256": sha256}


def oxide_table(dielectric_path, energies_path):
    from pymatgen.core import Composition
    from pymatgen.io.vasp.inputs import Poscar

    dielectric = json.loads(dielectric_path.read_text(encoding="utf-8"))
    energies = pd.read_csv(
        energies_path, usecols=["material_id", "formula", "energy_above_hull"]
    ).set_index("material_id", verify_integrity=True)
    rows = []
    oxide_count = 0
    for item in dielectric:
        meta = item["meta"]
        composition = Composition(meta["formula"]).fractional_composition
        elements = composition.get_el_amt_dict()
        cations = elements.keys() - {"O"}
        if "O" not in elements or not 1 <= len(cations) <= 2 or not cations <= OXIDE_CATIONS:
            continue
        oxide_count += 1
        mp_id = meta["material_id"]
        if mp_id not in energies.index:
            continue
        mp = energies.loc[mp_id]
        if not composition.almost_equals(Composition(mp["formula"]).fractional_composition):
            continue
        structure = Poscar.from_str(meta["poscar"], read_velocities=False).structure
        rows.append(
            {
                "material_id": mp_id,
                "formula": meta["formula"],
                **{f"fraction_{symbol}": fraction for symbol, fraction in elements.items()},
                "space_group": meta["space_group"],
                "volume_per_atom_A3": structure.volume / len(structure),
                "band_gap_eV": item["band_gap"],
                "energy_above_hull_eV_per_atom": mp["energy_above_hull"],
                "relative_permittivity": item["poly_total"],
            }
        )
    table = pd.DataFrame(rows).set_index("material_id", verify_integrity=True).sort_index()
    fractions = sorted(table.filter(like="fraction_").columns)
    table[fractions] = table[fractions].fillna(0.0)
    properties = [
        "space_group",
        "volume_per_atom_A3",
        "band_gap_eV",
        "energy_above_hull_eV_per_atom",
        "relative_permittivity",
    ]
    return table[["formula", *fractions, *properties]].reset_index(), len(dielectric), oxide_count


def conductivity_table(path):
    raw = pd.read_csv(path)
    recipe = ["P3HT", "D1", "D2", "D6", "D8"]
    columns = {f"{name} content (%)": f"{name}_pct" for name in recipe}
    table = raw.rename(columns={**columns, "Conductivity (measured) (S/cm)": "conductivity_S_cm"})
    table["source_rows"] = table.index + 2  # The CSV header is line 1.
    catalog = table.groupby(list(columns.values()), sort=True, as_index=False).agg(
        conductivity_S_cm=("conductivity_S_cm", "mean"),
        measurements=("conductivity_S_cm", "size"),
        source_rows=("source_rows", lambda rows: ";".join(map(str, rows))),
    )
    return catalog, len(raw)


def electronic_catalogs(folder):
    dielectric, dielectric_source = verified_source(folder, "dielectric")
    energies, energy_source = verified_source(folder, "mp_energies")
    conductivity, conductivity_source = verified_source(folder, "p3ht_cnt")
    oxides, dielectric_count, oxide_count = oxide_table(dielectric, energies)
    recipes, conductivity_count = conductivity_table(conductivity)
    return (
        (
            "mp_dielectric",
            oxides,
            ["relative_permittivity"],
            {
                **dielectric_source,
                "source_rows": dielectric_count,
                "oxide_rows_before_join": oxide_count,
                "energy_source": {**energy_source, "database_version": "v2022.10.28"},
            },
        ),
        (
            "p3ht_cnt",
            recipes,
            ["conductivity_S_cm"],
            {
                **conductivity_source,
                "source_rows": conductivity_count,
            },
        ),
    )


def original_catalogs(folder):
    supercon = source_file("supercon", folder)
    titanium = source_file("titanium", folder)
    composition, compositions = measured_table(
        supercon_data(supercon), ELEMENTS, ("critical_temp",)
    )
    titanium_table, titanium_count = measured_table(
        titanium_data(titanium),
        ("laser_power_W", "scan_speed_mm_per_s"),
        ("tensile_strength_MPa", "mean_roughness_um"),
    )
    descriptors = descriptor_table(supercon)
    tables = (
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
    return (
        (
            case,
            table,
            outcomes,
            {
                "source_url": SOURCES[source][1],
                "source_sha256": SOURCES[source][2],
                "source_rows": count,
            },
        )
        for case, source, table, outcomes, count in tables
    )


def write_catalogs(output, catalogs, *, float_format=None):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "material-catalogs.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    for case, table, outcomes, provenance in catalogs:
        raw = table.to_csv(index=False, lineterminator="\n", float_format=float_format).encode()
        filename = f"{case}-catalog.csv.gz"
        with (
            (output / filename).open("wb") as file,
            gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as archive,
        ):
            archive.write(raw)
        manifest[case] = {
            "file": filename,
            "csv_sha256": hashlib.sha256(raw).hexdigest(),
            **provenance,
            "candidates": len(table),
            "outcomes": outcomes,
        }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--electronic-materials", action="store_true")
    args = parser.parse_args()

    if args.electronic_materials:
        write_catalogs(args.output, electronic_catalogs(args.data_dir), float_format="%.10g")
    else:
        write_catalogs(args.output, original_catalogs(args.data_dir))


if __name__ == "__main__":
    main()
