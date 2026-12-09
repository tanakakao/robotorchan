"""Build offline WBM crystal candidates and Materials Project historical compositions."""

from __future__ import annotations

import argparse
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .export_material_case_data import write_catalogs

MP_URL = "https://ndownloader.figshare.com/files/49083124"
MP_SHA256 = "046814c1c556e0e5c9531df00650c56cb197b2c01ba22695a46efcfb4876a4a8"
WBM_URL = "https://ndownloader.figshare.com/files/64706751"
WBM_SHA256 = "adbdd8b24086d4888195d8894c77f6d5fb29ce33bbb5d7d3898b4d79e964dc54"
WBM_HULL = "e_above_hull_mp2020_corrected_ppd_mp"
COMPOSITION = re.compile(r"([A-Z][a-z]?|\([^()]+\))([0-9]+(?:\.[0-9]+)?)?")
ELEMENTS = (
    "O",
    "Li",
    "Na",
    "K",
    "Mg",
    "Ca",
    "Sr",
    "Ba",
    "Al",
    "Si",
    "Ti",
    "Zr",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Sn",
    "Y",
    "Nb",
    "Ta",
    "W",
    "Mo",
)
FEATURES = [f"fraction_{el}" for el in ELEMENTS]


def read_pinned(path: Path, digest: str, columns: list[str]) -> pd.DataFrame:
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected input checksum for {path.name}.")
    return pd.read_csv(path, usecols=columns).dropna(subset=columns)


def formula_counts(formula: str) -> dict[str, float]:
    pieces = COMPOSITION.findall(formula)
    if "".join(part + count for part, count in pieces) != formula or not pieces:
        raise ValueError(f"Unexpected formula format: {formula}")
    counts = {}
    for part, count in pieces:
        factor = float(count) if count else 1.0
        group = formula_counts(part[1:-1]) if part.startswith("(") else {part: 1.0}
        for element, amount in group.items():
            counts[element] = counts.get(element, 0.0) + factor * amount
    return counts


def parse_formula(formula: str) -> dict[str, float]:
    counts = formula_counts(re.sub(r"\s+", "", formula))
    total = sum(counts.values())
    return {element: value / total for element, value in counts.items()}


def with_fractions(df):
    fractions = pd.DataFrame(df.formula.map(parse_formula).tolist(), index=df.index)
    fractions = fractions.reindex(columns=list(ELEMENTS)).fillna(0.0)
    if not np.allclose(fractions.sum(axis=1), 1.0):
        raise ValueError("Expected unit-sum atomic fractions.")
    return df.join(fractions.set_axis(FEATURES, axis=1))


def with_mp_hull(wbm, mp):
    # An MP-only reference is the lowest-energy mixture with the same composition.
    parts = []
    for system, subset in wbm.groupby("system"):
        columns = [f"fraction_{element}" for element in system.split("-")]
        other = [name for name in FEATURES if name not in columns]
        compatible = mp.loc[mp[other].eq(0).all(axis=1)]
        equality = compatible[columns].to_numpy().T
        objectives = compatible["formation_eV_per_atom"].to_numpy()
        scores = {}
        for fractions in subset[columns].drop_duplicates().itertuples(index=False, name=None):
            result = linprog(
                objectives, A_eq=equality, b_eq=fractions, bounds=(0, None), method="highs"
            )
            if not result.success:
                raise ValueError(f"Cannot construct a historical reference hull for {system}.")
            scores[fractions] = result.fun
        hull = [
            scores[fractions] for fractions in subset[columns].itertuples(index=False, name=None)
        ]
        parts.append(subset.assign(mp_reference_eV_per_atom=hull))
    return pd.concat(parts).sort_values("material_id")


def catalogs(mp_path: Path, wbm_path: Path):
    mp = read_pinned(mp_path, MP_SHA256, ["material_id", "formula", "formation_energy_per_atom"])
    wbm = read_pinned(wbm_path, WBM_SHA256, ["material_id", "formula", WBM_HULL])
    wbm = wbm[wbm["material_id"].str.startswith("wbm-3-")].copy()
    systems = wbm["formula"].map(lambda value: frozenset(re.findall("[A-Z][a-z]?", value)))
    keep = systems.map(
        lambda system: "O" in system and len(system) in (2, 3) and system <= set(ELEMENTS)
    )
    wbm = wbm.loc[keep].rename(columns={WBM_HULL: "dft_hull_eV_per_atom"})
    systems = systems.loc[keep]
    wbm["system"] = systems.map(lambda system: "-".join(sorted(system)))

    historical_systems = set(systems)
    historical_systems.update(system - {el} for system in systems for el in system)
    historical_systems.update(frozenset({el}) for system in systems for el in system)
    relevant = mp["formula"].map(lambda value: frozenset(re.findall("[A-Z][a-z]?", value)))
    mp = mp.loc[relevant.isin(historical_systems)].rename(
        columns={"formation_energy_per_atom": "formation_eV_per_atom"}
    )
    mp = with_fractions(mp)
    mp = (
        mp.sort_values(["formation_eV_per_atom", "material_id"])
        .drop_duplicates(FEATURES)
        .sort_values("material_id")
    )
    wbm = with_mp_hull(with_fractions(wbm), mp)
    sources = (
        (
            "wbm_mp_history",
            mp[["material_id", "formula", *FEATURES, "formation_eV_per_atom"]],
            ["formation_eV_per_atom"],
            {"source_url": MP_URL, "source_sha256": MP_SHA256, "database_version": "v2022.10.28"},
        ),
        (
            "wbm_oxide_screening",
            wbm[
                [
                    "material_id",
                    "formula",
                    "system",
                    *FEATURES,
                    "mp_reference_eV_per_atom",
                    "dft_hull_eV_per_atom",
                ]
            ],
            ["dft_hull_eV_per_atom"],
            {"source_url": WBM_URL, "source_sha256": WBM_SHA256, "generation_step": 3},
        ),
    )
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mp-energies", type=Path, required=True)
    parser.add_argument("--wbm-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_catalogs(args.output, catalogs(args.mp_energies, args.wbm_summary), float_format="%.10g")


if __name__ == "__main__":
    main()
