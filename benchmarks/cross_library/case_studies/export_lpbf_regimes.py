"""Join LPBF optical measurements to the study's microscopy annotations."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import grey_closing, grey_opening

from .export_material_case_data import write_catalogs

SIGNALS_URL = "https://zenodo.org/records/13380755/files/Neuchatel%20data.zip"
SIGNALS_SHA256 = "fafbfad391d50e5519aaf6d15bc364f8857df550c26276e0091a6bb7f4ed3f96"
SUPPLEMENT = (
    "https://github.com/GiulioMa/LPBF-SmartAM-Optical-Data/tree/"
    "50ccb1bab03c626cb9f83d9c4f44182f58dda439"
)
WORKBOOKS = {
    "Microscopy_1.xlsx": "885ee69284e301eccd9d9f7c19b32f9553ffb043e8496d666df4d560153346a2",
    "experiment_parameters_ref.xlsx": (
        "4043e796c158364fa10c9edfd706d0f42450203d85b3f638b036a99c4a0c9a3f"
    ),
    "experiment_parameters.xlsx": (
        "484efe2fdd183af47ccbb6c99944e4d1446e03b9ef31e45898a0f8bbefc207e8"
    ),
}
MATERIALS = {"SS": "316L", "Ti": "Ti64"}
REGIMES = {"C": 0, "CT": 1, "T": 1, "TK": 1, "K": 1}


def verify(path: Path, digest: str) -> Path:
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected input checksum for {path.name}.")
    return path


def assigned_conditions(supplement: Path) -> pd.DataFrame:
    labels_file, reference_file, acquisition_file = [
        verify(supplement / name, digest) for name, digest in WORKBOOKS.items()
    ]
    labels = pd.read_excel(labels_file).rename(columns={"Line": "reference_line"})
    reference = pd.read_excel(reference_file, sheet_name=None)
    acquisition = pd.read_excel(acquisition_file, sheet_name=None)
    process = ["Power (W)", "Speed (mm/s)"]
    pieces = []
    for cube, group in labels.groupby("Cube"):
        sheet = f"Cube{cube}"
        trace_order = acquisition[sheet][process].assign(
            trace_number=range(len(acquisition[sheet]))
        )
        crosswalk = reference[sheet][["#", *process]].rename(columns={"#": "reference_line"})
        matched = crosswalk.merge(trace_order, on=process, validate="one_to_one")
        pieces.append(group.merge(matched, on="reference_line", validate="many_to_one"))
    table = pd.concat(pieces).rename(
        columns={"Power (W)": "power_W", "Speed (mm/s)": "scan_speed_mm_s"}
    )
    table["material"] = table["Material"].map(MATERIALS)
    table["non_conduction"] = table["Mode"].map(REGIMES)
    keys = ["material", "Cube", "trace_number"]
    if len(table) != len(labels) or table.duplicated(keys).any() or table.isna().any().any():
        raise ValueError("Every microscopy label must match a unique optical trace pair.")
    return table.sort_values(keys)


def signal_features(archive: ZipFile, prefix: str, trace_number: int) -> dict[str, float]:
    traces = []
    for channel in (0, 1):
        with archive.open(f"{prefix}/channel_{channel}/File_{trace_number}.csv") as file:
            traces.append(np.loadtxt(file))
    if traces[0].shape != traces[1].shape or not np.isfinite(traces).all():
        raise ValueError(f"Invalid optical channels for {prefix}/File_{trace_number}.csv.")

    # Isolate active scan intervals from channel 0. At 200 kHz, 71 samples are 0.355 ms.
    above = (traces[0] > 0.10).astype(np.uint8)
    gate = grey_opening(grey_closing(above, size=71), size=71)
    edges = np.flatnonzero(np.diff(np.r_[False, gate.astype(bool), False]))
    if not len(edges):
        raise ValueError(f"No active optical scans for {prefix}/File_{trace_number}.csv.")
    intervals = list(zip(edges[::2], edges[1::2], strict=True))

    features = {"scan_count": len(intervals)}
    for channel, trace in enumerate(traces):
        stats = []
        for start, stop in intervals:
            scan = trace[start:stop]
            lower, median, upper = np.quantile(scan, (0.1, 0.5, 0.9))
            stats.append((median, upper - lower, scan.std()))
        for name, values in zip(("median", "p90_p10", "std"), np.asarray(stats).T, strict=True):
            features[f"ch{channel}_{name}_V"] = float(np.median(values))
    return features


def catalog(signals: Path, supplement: Path):
    conditions = assigned_conditions(supplement)
    rows = []
    with ZipFile(verify(signals, SIGNALS_SHA256)) as archive:
        for row in conditions.itertuples(index=False):
            prefix = f"Neuchatel_{row.material}/Cube{row.Cube}"
            rows.append(
                {
                    "condition_id": f"{row.material}-Cube{row.Cube}-File{row.trace_number}",
                    "material": row.material,
                    "cube": row.Cube,
                    "power_W": row.power_W,
                    "scan_speed_mm_s": row.scan_speed_mm_s,
                    "source_rows": f"{prefix}/channel_{{0,1}}/File_{row.trace_number}.csv",
                    **signal_features(archive, prefix, row.trace_number),
                    "non_conduction": row.non_conduction,
                }
            )
    return (
        "lpbf_optical_regimes",
        pd.DataFrame(rows),
        ["non_conduction"],
        {
            "source_url": SIGNALS_URL,
            "source_sha256": SIGNALS_SHA256,
            "supplement": SUPPLEMENT,
            "workbook_sha256": WORKBOOKS,
            "sampling_Hz": 200000,
            "optical_threshold_V": 0.10,
            "gate_samples": 71,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_catalogs(args.output, [catalog(args.signals, args.supplement)], float_format="%.10g")


if __name__ == "__main__":
    main()
