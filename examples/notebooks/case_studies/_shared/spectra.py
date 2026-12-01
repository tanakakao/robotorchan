"""Read the archived sensAIfood corn spectra without a network connection."""

from __future__ import annotations

import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

CORN_SHA256 = "967428a8f062e6e90294101af44e3b74ce8a242f1c6a9149f2896f88fcaec0e9"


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
