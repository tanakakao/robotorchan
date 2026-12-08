"""Export the Ti-6Al-4V equipment-transfer and HTEM optoelectronic case catalogs."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import isfinite
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from .export_material_case_data import write_catalogs

LPBF_URL = (
    "https://zenodo.org/records/6514897/files/"
    "Process%20Parameters%20and%20Properties%20LPBF%20v1.1.xlsx?download=1"
)
LPBF_SHA = "75ac50ee98ce42dc9ab046cc27dd971b56919a732d221493b77c197005a20d00"
LPBF_TASKS = {"Ali": "AM250", "Mierzejewska": "M280", "Xu": "280HL"}
PROCESS = ("power_W", "speed_mm_s", "layer_um", "hatch_um")
LPBF_OUTCOMES = ["yield_strength_MPa", "elongation_pct"]

HTEM_API = "https://htem-api.nlr.gov/api"
HTEM_LIBRARIES = (7523, 7536, 7541, 7542)
HTEM_OUTCOMES = ["visible_transmittance", "conductivity_S_cm"]
OXIDES = ("ZnO", "NiO", "CoO")


def lpbf_catalog(path: Path):
    if sha256(path.read_bytes()).hexdigest() != LPBF_SHA:
        raise ValueError("The LPBF workbook does not match the v1.1 source.")
    # The workbook repeats category headings. Use the original column indexes.
    table = pd.read_excel(
        path, header=None, skiprows=2, usecols=[0, 1, 5, 6, 7, 8, 9, 22, 34, 35, 36, 40]
    )
    table.columns = [
        "alloy",
        "study",
        "machine",
        *PROCESS,
        "treated",
        "test_C",
        "direction",
        *LPBF_OUTCOMES,
    ]
    table["source_row"] = table.index + 3
    raw_rows = len(table)
    selected = table.loc[
        table["alloy"].eq("TI6Al4V")
        & table["study"].map(LPBF_TASKS).eq(table["machine"])
        & table["treated"].eq("N")
        & table["test_C"].eq(25)
        & table["direction"].eq("TD")
    ].dropna(subset=[*PROCESS, *LPBF_OUTCOMES])
    keys = ["study", "machine", *PROCESS]
    catalog = selected.groupby(keys, sort=True, as_index=False).agg(
        yield_strength_MPa=("yield_strength_MPa", "mean"),
        elongation_pct=("elongation_pct", "mean"),
        source_rows=("source_row", lambda rows: ";".join(map(str, rows))),
    )
    provenance = {
        "source_url": LPBF_URL,
        "source_sha256": LPBF_SHA,
        "source_rows": raw_rows,
        "selected_rows": len(selected),
    }
    return "lpbf_ti64_transfer", catalog, LPBF_OUTCOMES, provenance


def htem_response(cache: Path, kind: str, number: int, download: bool) -> dict:
    path = cache / f"{kind}-{number}.json"
    if path.exists():
        raw = path.read_bytes()
    elif download:
        with urlopen(f"{HTEM_API}/{kind}/{number}", timeout=30) as response:
            raw = response.read()
    else:
        raise FileNotFoundError(f"{path} (or run the exporter with --download-htem)")
    result = json.loads(raw)
    if result["id"] != number:
        raise ValueError(f"HTEM response does not match {kind} ID {number}.")
    if not path.exists():
        path.write_bytes(raw)
    return result


def htem_catalog(cache: Path, *, download: bool):
    if download:
        cache.mkdir(parents=True, exist_ok=True)

    rows = []
    source_rows = 0
    with ThreadPoolExecutor(max_workers=8 if download else 1) as pool:
        for library_id in HTEM_LIBRARIES:
            lib = htem_response(cache, "sample_library", library_id, download)
            if lib["data_access"] != "public":
                raise ValueError(f"Expected public access for HTEM library {library_id}.")
            compounds = dict(zip(lib["deposition_compounds"], lib["deposition_power"], strict=True))
            gas = dict(zip(lib["deposition_gases"], lib["deposition_gas_flow_sccm"], strict=True))
            recipe = {
                "library_id": library_id,
                "deposition_C": lib["deposition_initial_temp_c"],
                "NiO_power_W": compounds["NiO"],
                "O2_flow_sccm": gas["OXYGEN"],
                "Ar_flow_sccm": gas["ARGON"],
                "deposition_min": lib["deposition_sample_time_min"],
            }
            sample_ids = sorted(lib["sample_ids"])
            source_rows += len(sample_ids)
            samples = pool.map(lambda i: htem_response(cache, "sample", i, download), sample_ids)
            for sample in samples:
                if sample["sample_library_id"] != library_id:
                    raise ValueError("HTEM sample-to-library join does not match.")
                transmittance = sample.get("opt_average_vis_trans")
                conductivity = sample.get("fpm_conductivity")
                if (
                    transmittance is None
                    or not 0 <= transmittance <= 1
                    or conductivity is None
                    or not isfinite(conductivity)
                    or conductivity <= 0
                ):
                    continue
                concentration = dict(
                    zip(sample["xrf_compounds"], sample["xrf_concentration"], strict=True)
                )
                composition = [concentration[name] for name in OXIDES]
                if (
                    any(not isfinite(value) or value < 0 for value in composition)
                    or sum(composition) <= 0
                ):
                    continue
                rows.append(
                    {
                        "sample_id": sample["id"],
                        "position": sample["position"],
                        **recipe,
                        **{
                            f"{oxide}_fraction": value / sum(composition)
                            for oxide, value in zip(OXIDES, composition, strict=True)
                        },
                        "visible_transmittance": transmittance,
                        "conductivity_S_cm": conductivity,
                    }
                )
    catalog = pd.DataFrame(rows).sort_values(["library_id", "position"])
    if not catalog["sample_id"].is_unique or set(catalog["library_id"]) != set(HTEM_LIBRARIES):
        raise ValueError("Expected uniquely identified samples from all selected HTEM libraries.")
    provenance = {
        "source_url": "https://doi.org/10.7799/1407128",
        "api_url": HTEM_API,
        "library_ids": HTEM_LIBRARIES,
        "source_rows": source_rows,
    }
    return "htem_znnicoo", catalog, HTEM_OUTCOMES, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lpbf-workbook", type=Path, required=True)
    parser.add_argument("--htem-cache", type=Path, required=True)
    parser.add_argument("--download-htem", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    catalogs = [
        lpbf_catalog(args.lpbf_workbook),
        htem_catalog(args.htem_cache, download=args.download_htem),
    ]
    write_catalogs(args.output, catalogs, float_format="%.10g")


if __name__ == "__main__":
    main()
