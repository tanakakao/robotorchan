"""Read fixed spectra snapshots without a network connection."""

from __future__ import annotations

import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

CORN_SHA256 = "967428a8f062e6e90294101af44e3b74ce8a242f1c6a9149f2896f88fcaec0e9"
FEGAPD_XRD_SHA256 = "e0de55e614c34e2c12a0f663fa58b2787bd576d21ed3ef006f3dc994b861f944"


def load_corn_spectra(snapshot: Path) -> tuple[np.ndarray, pd.DataFrame, pd.Series]:
    """Return wavelengths (nm), sample-indexed spectra, and reference moisture."""
    raw = gzip.decompress(snapshot.read_bytes())
    if sha256(raw).hexdigest() != CORN_SHA256:
        raise ValueError("The corn Perten snapshot does not match the source CSV.")
    wavelengths = np.arange(950, 1651, 5)
    table = pd.read_csv(BytesIO(raw)).set_index("ID", verify_integrity=True)
    spectra = table[wavelengths.astype(str)]
    moisture = table["Moisture"]
    if len(table) != 150 or not np.isfinite(table[[*spectra.columns, "Moisture"]]).all().all():
        raise ValueError("Expected 150 complete corn spectra and moisture measurements.")
    return wavelengths, spectra, moisture


def load_fegapd_xrd(snapshot: Path) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Return diffraction angles, atomic fractions, and measured window intensities."""
    raw = gzip.decompress(snapshot.read_bytes())
    if sha256(raw).hexdigest() != FEGAPD_XRD_SHA256:
        raise ValueError("The Fe-Ga-Pd XRD snapshot does not match the exported CSV.")
    table = pd.read_csv(BytesIO(raw)).set_index("sample_id", verify_integrity=True)
    composition = table[["Fe", "Ga", "Pd"]]
    spectra = table.drop(columns=composition.columns)
    return spectra.columns.to_numpy(dtype=float), composition, spectra
